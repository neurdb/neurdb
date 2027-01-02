"""Experiment baselines for the search step of ``PREDICT ... TRAIN ptnas``.

They replace only the architecture-selection step of :func:`core.run.search_and_train`; data
handling, the validation split and the final training of the chosen architecture stay identical:

- ``eanas``: training-based NAS (regularized evolution). Every candidate is trained for
  ``EA_EVAL_EPOCHS`` epochs and scored by its validation metric, until the time budget is spent.
- ``fixed:<c1>-<c2>-...``: no search; one fixed ResNet architecture is trained directly.

Selected per PREDICT by the experiment driver through the file named in
``$NEURDB_PTNAS_STRATEGY_FILE`` (content ``ptnas``, ``eanas`` or ``fixed:...``); without that
variable, or with ``ptnas``, the regular pTNAS search runs.
"""

from __future__ import annotations

import collections
import os
import random
import time
from typing import Callable, Dict, List

import torch
import torch_frame.data

from . import ptnas_full as pf
from .encoders import construct_stype_encoder_dict, default_stype_encoder_cls_kwargs
from .search_space import PTNASResNet
from .table_data import TaskType

# final training of the chosen architecture, as in core.run.search_and_train
FINAL = dict(
    lr=0.001, batch=256, dropout=0.2, max_batches=20, early_stop=10, epochs=200
)
EA_POPULATION, EA_SAMPLE, EA_EVAL_EPOCHS = 10, 3, 3


def _build(arch, table_data):
    return pf.build_model(
        space_name="resnet",
        arch=arch,
        table_data=table_data,
        stype_encoder_dict=construct_stype_encoder_dict(
            default_stype_encoder_cls_kwargs
        ),
        dropout_prob=FINAL["dropout"],
        out_channels=1,
    )


def _loaders(table_data):
    return (
        torch_frame.data.DataLoader(
            table_data.train_tf, batch_size=FINAL["batch"], shuffle=True
        ),
        torch_frame.data.DataLoader(
            table_data.val_tf, batch_size=FINAL["batch"], shuffle=False
        ),
    )


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _final_train(arch, state, trained_epochs, table_data, is_reg, dev):
    """Step 3 of core.run.search_and_train: warm-started training of the chosen architecture."""
    t0 = time.time()
    model = _build(arch, table_data)
    if is_reg:
        pf.deactivate_dropout(model)
    if state is not None:
        model.load_state_dict(state)
    train_loader, val_loader = _loaders(table_data)
    extra = max(0, FINAL["epochs"] - trained_epochs)
    if extra > 0:
        model, _ = pf.train_model(
            model,
            train_loader,
            val_loader,
            is_reg,
            num_epochs=extra,
            lr=FINAL["lr"],
            max_batches_per_epoch=FINAL["max_batches"],
            early_stop_patience=FINAL["early_stop"],
        )
    _sync(dev)
    return model, time.time() - t0, extra


def _result(model, arch, best_val, is_reg, t_search, t_final, trained, extra, strategy):
    return {
        "model": model,
        "arch": list(arch),
        "best_val": float(best_val),
        "is_regression": is_reg,
        "config": {"population": EA_POPULATION, "generations": 0, "top_k": 0},
        "timings": {"filter_s": 0.0, "refine_s": t_search, "final_train_s": t_final},
        "sh_epochs": int(trained),
        "extra_epochs": int(extra),
        "strategy": strategy,
    }


def _setup(device, seed):
    dev = torch.device(device)
    pf.device = dev
    pf.set_seed(seed)
    random.seed(seed)
    return dev


def eanas_search_and_train(
    table_data,
    *,
    given_time_budget=None,
    device="cuda:0",
    seed=42,
    log: Callable[..., None] = lambda *a, **k: None,
    **_,
) -> Dict:
    dev = _setup(device, seed)
    is_reg = table_data.task_type == TaskType.REGRESSION
    train_loader, val_loader = _loaders(table_data)
    better = (lambda a, b: a < b) if is_reg else (lambda a, b: a > b)

    def evaluate(arch):
        model = _build(arch, table_data)
        model, _ = pf.train_model(
            model,
            train_loader,
            val_loader,
            is_reg,
            num_epochs=EA_EVAL_EPOCHS,
            lr=FINAL["lr"],
            max_batches_per_epoch=FINAL["max_batches"],
            early_stop_patience=FINAL["early_stop"],
        )
        val = pf.evaluate_model(model, val_loader, is_reg)[0]
        return {
            "arch": list(arch),
            "val": float(val),
            "state": pf.clone_state_dict_to_cpu(model),
        }

    t0 = time.time()
    deadline = t0 + float(given_time_budget or 10.0)
    population, best, n_eval = collections.deque(), None, 0
    while best is None or time.time() < deadline:
        if len(population) < EA_POPULATION:
            arch = [
                random.choice(PTNASResNet.space_channels)
                for _ in range(random.choice(PTNASResNet.space_blocks))
            ]
        else:
            sample = random.sample(list(population), EA_SAMPLE)
            parent = (
                min(sample, key=lambda r: r["val"])
                if is_reg
                else max(sample, key=lambda r: r["val"])
            )
            arch = PTNASResNet.mutate_architecture(parent["arch"], 0.3)
        rec = evaluate(arch)
        n_eval += 1
        population.append(rec)
        if len(population) > EA_POPULATION:
            population.popleft()
        if best is None or better(rec["val"], best["val"]):
            best = rec
    _sync(dev)
    t_search = time.time() - t0
    log(
        "eanas search done",
        evaluated=n_eval,
        best_arch=best["arch"],
        best_val=round(best["val"], 5),
        search_s=round(t_search, 2),
    )
    model, t_final, extra = _final_train(
        best["arch"], best["state"], EA_EVAL_EPOCHS, table_data, is_reg, dev
    )
    return _result(
        model,
        best["arch"],
        best["val"],
        is_reg,
        t_search,
        t_final,
        EA_EVAL_EPOCHS,
        extra,
        "eanas",
    )


def fixed_search_and_train(arch: List[int]):
    def run(table_data, *, device="cuda:0", seed=42, **_) -> Dict:
        dev = _setup(device, seed)
        is_reg = table_data.task_type == TaskType.REGRESSION
        model, t_final, extra = _final_train(arch, None, 0, table_data, is_reg, dev)
        val = pf.evaluate_model(model, _loaders(table_data)[1], is_reg)[0]
        return _result(model, arch, val, is_reg, 0.0, t_final, 0, extra, "fixed")

    return run


def select_search_fn(default: Callable) -> Callable:
    """The search step for this PREDICT: pTNAS (default) or an experiment baseline."""
    path = os.environ.get("NEURDB_PTNAS_STRATEGY_FILE")
    if not path or not os.path.exists(path):
        return default
    strategy = open(path).read().strip()
    if strategy in ("", "ptnas"):
        return default
    if strategy == "eanas":
        return eanas_search_and_train
    if strategy.startswith("fixed:"):
        return fixed_search_and_train(
            [int(c) for c in strategy[len("fixed:") :].split("-")]
        )
    raise ValueError(f"unknown pTNAS strategy {strategy!r} in {path}")
