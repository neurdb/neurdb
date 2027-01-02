"""Filtering operator of NeurMO on CPU workers.

The filtering phase of the pTNAS search scores many architectures with the
zero-cost pTProxy: each score builds a small network and runs two forward
passes and one backward pass on a mini-batch. This is light work that gains
little from a GPU, so NeurRT places it on CPU workers and keeps the GPU for
the refinement phase (successive halving) and the final training.

The EA stays the controller in the calling process. It hands each generation
to :meth:`CPUFilter.score_many`, which splits the new architectures over the
workers and returns when all of them are scored, so the EA itself is
unchanged.

Workers. A process pool is shared by all searches of the AI engine: it is
created on first use (or ahead of time by :func:`prewarm`) and lives as long
as the AI engine. The workers are spawned, not forked: autograd cannot run
in a process forked after the parent has used autograd, and the AI engine
trains models all the time. While the workers are spawned the entry module
of the parent is hidden, because the AI engine's ``server.py`` starts the
server when it is imported. Each worker imports ``neurdbrt.app`` first (the
import order the AI engine needs), runs one intra-op thread and never uses
CUDA. A worker exits when the AI engine exits. A task carries the column
statistics of the table, the mini-batch the proxy reads and the architectures.

Data. pTProxy reads a mini-batch of real rows, sampled from the training
table and encoded once by the search; every architecture is scored on the
same mini-batch. (pTNAS itself feeds a tensor of ones of the same shape.)

Every architecture is scored with its own seed, derived from the search seed
and the architecture, so a score depends neither on the number of workers
nor on the order in which architectures are scored. If the pool cannot be
started or breaks, the scores are computed in the calling process.
"""

from __future__ import annotations

import atexit
import importlib
import multiprocessing as mp
import os
import sys
import threading
import time
import traceback
import types
import zlib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .core import ptnas_full as pf
from .core.encoders import (
    construct_stype_encoder_dict,
    default_stype_encoder_cls_kwargs,
)
from .core.proxies.ptproxy import ptproxy_score

DEFAULT_WORKERS = 4
FAILED_SCORE = -1e10  # an architecture that cannot be built or scored ranks last

_POOL: Optional[ProcessPoolExecutor] = None
_POOL_WORKERS = 0
_POOL_LOCK = threading.Lock()


def filter_workers() -> int:
    """Number of CPU workers, from ``NEURDB_PTNAS_FILTER_WORKERS`` (1 = in-process)."""
    try:
        n = int(os.environ.get("NEURDB_PTNAS_FILTER_WORKERS", DEFAULT_WORKERS))
    except ValueError:
        n = DEFAULT_WORKERS
    return max(1, min(n, os.cpu_count() or 1))


def arch_seed(seed: int, arch: Sequence[int]) -> int:
    key = ",".join(str(int(w)) for w in arch).encode()
    return (int(seed) * 1_000_003 + zlib.crc32(key)) % (2**31 - 1)


# -- scoring (calling process and workers) ------------------------------------


def _score_one(ctx: Dict, arch: Sequence[int]) -> Tuple[float, Optional[str]]:
    # seed only the CPU generator: torch.manual_seed would also reseed CUDA,
    # which the refinement phase of the calling process uses
    torch.default_generator.manual_seed(arch_seed(ctx["seed"], arch))
    try:
        model = pf.build_model(
            space_name=ctx["space_name"],
            arch=list(arch),
            table_data=ctx["meta"],
            stype_encoder_dict=construct_stype_encoder_dict(
                default_stype_encoder_cls_kwargs
            ),
            dropout_prob=0.2,
            out_channels=1,
            device="cpu",
        )
        net = model.mlp if ctx["space_name"] == "mlp" else model.backbone
        score, _ = ptproxy_score(
            arch=net,
            batch_data=ctx["x"],
            device="cpu",
            use_wo_embedding=False,
            linearize_target=None,
            epsilon=1e-5,
            weight_mode="traj_width",
            use_fp64=False,
            respect_input=True,  # score on the rows, not on a tensor of ones
        )
    except Exception:
        return FAILED_SCORE, traceback.format_exc(limit=3)
    return float(score), None


def _score_chunk(
    task: Tuple[Dict, List[Tuple[int, ...]]],
) -> List[Tuple[float, Optional[str]]]:
    ctx, archs = task
    torch.set_num_threads(1)
    return [_score_one(ctx, a) for a in archs]


_WATCHDOG: Optional[threading.Thread] = None


def _exit_with_parent(parent: int) -> None:
    # a worker blocks on its task queue and would outlive the AI engine
    while os.getppid() == parent:
        time.sleep(2.0)
    os._exit(0)


def _noop(_=None) -> int:
    # the first task of every worker: it also starts the parent watchdog
    global _WATCHDOG
    if _WATCHDOG is None:
        _WATCHDOG = threading.Thread(
            target=_exit_with_parent,
            args=(os.getppid(),),
            name="ptnas-watchdog",
            daemon=True,
        )
        _WATCHDOG.start()
    return os.getpid()


# -- worker pool ----------------------------------------------------------------


def _spawn_pool(n: int) -> ProcessPoolExecutor:
    pool = ProcessPoolExecutor(
        max_workers=n,
        mp_context=mp.get_context("spawn"),
        initializer=importlib.import_module,
        initargs=("neurdbrt.app",),
    )
    main = sys.modules.get("__main__")
    saved = {
        k: main.__dict__[k]
        for k in ("__file__", "__spec__")
        if main and k in main.__dict__
    }
    try:
        # hide the entry module, so that the workers do not import server.py
        if main is not None:
            main.__dict__.pop("__file__", None)
            main.__spec__ = None
        # one task per worker: the pool starts all of its workers now, while hidden
        futures = [pool.submit(_noop) for _ in range(n)]
    finally:
        if main is not None:
            main.__dict__.update(saved)
    for f in futures:
        f.result()
    return pool


def get_pool(n: int) -> Optional[ProcessPoolExecutor]:
    """The shared pool with ``n`` workers, or None if it cannot be started."""
    global _POOL, _POOL_WORKERS
    with _POOL_LOCK:
        if _POOL is not None and _POOL_WORKERS == n:
            return _POOL
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None
        try:
            _POOL, _POOL_WORKERS = _spawn_pool(n), n
        except Exception:
            _POOL, _POOL_WORKERS = None, 0
        return _POOL


def _drop_pool(pool: ProcessPoolExecutor) -> None:
    global _POOL, _POOL_WORKERS
    with _POOL_LOCK:
        if _POOL is pool:
            _POOL, _POOL_WORKERS = None, 0
    pool.shutdown(wait=False, cancel_futures=True)


def prewarm(background: bool = True) -> None:
    """Start the pool ahead of the first search (``NEURDB_PTNAS_FILTER_PREWARM=0`` disables it)."""
    n = filter_workers()
    if n <= 1 or os.environ.get("NEURDB_PTNAS_FILTER_PREWARM", "1") == "0":
        return
    if background:
        threading.Thread(
            target=get_pool, args=(n,), name="ptnas-prewarm", daemon=True
        ).start()
    else:
        get_pool(n)


@atexit.register
def _shutdown_pool() -> None:
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)


# -- the filtering operator -----------------------------------------------------


class CPUFilter:
    """Scores architectures with pTProxy on CPU workers, for one search."""

    def __init__(
        self,
        table_data,
        space_name: str,
        x: torch.Tensor,
        seed: int,
        workers: Optional[int] = None,
    ):
        meta = types.SimpleNamespace(
            col_stats=table_data.col_stats, col_names_dict=table_data.col_names_dict
        )
        self.ctx = dict(
            meta=meta,
            space_name=space_name,
            x=x.detach().to("cpu").contiguous(),
            seed=int(seed),
        )
        self.workers = filter_workers() if workers is None else max(1, int(workers))
        self.n_scored = 0
        self.n_failed = 0
        self.n_in_process = 0
        self.first_error: Optional[str] = None
        self._pool: Optional[ProcessPoolExecutor] = None

    def __enter__(self) -> "CPUFilter":
        if self.workers > 1:
            self._pool = get_pool(self.workers)
        return self

    def __exit__(self, *exc) -> None:
        self._pool = None  # the pool is shared; it outlives the search

    def _in_process(
        self, archs: List[Tuple[int, ...]]
    ) -> List[Tuple[float, Optional[str]]]:
        # one intra-op thread, and the caller's RNG state is kept
        self.n_in_process += len(archs)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.random.fork_rng(devices=[]):
                return [_score_one(self.ctx, a) for a in archs]
        finally:
            torch.set_num_threads(threads)

    def score_many(self, archs: Sequence[Sequence[int]]) -> List[float]:
        archs = [tuple(int(w) for w in a) for a in archs]
        self.n_scored += len(archs)
        results = None
        if self._pool is not None and len(archs) > 1:
            # round-robin chunks, one per worker, then put the results back in order
            n = min(self.workers, len(archs))
            chunks = [archs[i::n] for i in range(n)]
            try:
                results = [None] * len(archs)
                for i, part in enumerate(
                    self._pool.map(_score_chunk, [(self.ctx, c) for c in chunks])
                ):
                    results[i::n] = part
            except BrokenProcessPool:
                _drop_pool(self._pool)
                self._pool, results = None, None
        if results is None:
            results = self._in_process(archs)
        for _, err in results:
            if err is not None:
                self.n_failed += 1
                if self.first_error is None:
                    self.first_error = err
        return [score for score, _ in results]


def make_evaluate(flt: CPUFilter) -> Callable[[Sequence[int]], float]:
    """The EA's evaluation function, with a per-search score cache.

    ``evaluate.evaluate_many`` scores a whole generation in one call, so the EA
    hands each generation to the workers at once.
    """
    cache: Dict[Tuple[int, ...], float] = {}

    def evaluate_many(archs: Sequence[Sequence[int]]) -> List[float]:
        keys = [tuple(int(w) for w in a) for a in archs]
        todo = list(dict.fromkeys(k for k in keys if k not in cache))
        if todo:
            for k, s in zip(todo, flt.score_many(todo)):
                cache[k] = s
        return [cache[k] for k in keys]

    def evaluate(arch: Sequence[int]) -> float:
        return evaluate_many([arch])[0]

    evaluate.evaluate_many = evaluate_many
    evaluate.score_cache = cache
    return evaluate
