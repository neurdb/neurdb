"""pTNAS runtime model builder (search-then-train path of PREDICT).

``PREDICT ... TRAIN ptnas`` is the second physical implementation of the
PREDICT operator, next to the in-context ``tabpfn``. It uses the same typed
payload and the same two-phase protocol:

- :meth:`train` collects the labelled rows (rows whose target is NULL are
  prediction-only and skipped), then runs a pTNAS search within the budget
  set by ``nr_search_budget`` and trains the chosen architecture. The fitted
  :class:`~.stateful.StatefulPTNAS` is exposed as ``self.model`` so ``Setup``
  can keep it in the in-process session store keyed by ``model_id``.
- :meth:`inference` predicts each streamed batch and sends the results back
  per batch.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from neurdbrt.app.msg import InferenceResultResponse
from neurdbrt.app.ws import WebsocketSender
from neurdbrt.dataloader import StreamingDataSet
from neurdbrt.log import logger

from ..base import BuilderBase
from ..tabpfn.model import REGRESSION
from ..typed import record_stage, split_labelled
from .stateful import StatefulPTNAS


class PTNASModelBuilder(BuilderBase):
    def __init__(self, args):
        super().__init__(args)
        self._logger = logger.bind(model="pTNAS")
        self._task_type: str = REGRESSION
        self._stype_hints: Dict[str, str] = {}
        self._id_cols: Sequence[str] = ()
        self._search_budget: Optional[float] = None

    def configure(
        self,
        *,
        task_type: Optional[str] = None,
        stype_hints: Optional[Dict[str, str]] = None,
        id_cols: Optional[Sequence[str]] = None,
        search_budget: Optional[float] = None,
    ):
        if task_type is not None:
            self._task_type = task_type
        if stype_hints is not None:
            self._stype_hints = dict(stype_hints)
        if id_cols is not None:
            self._id_cols = list(id_cols)
        if search_budget:
            self._search_budget = float(search_budget)
        return self

    @staticmethod
    def _device() -> str:
        return os.environ.get("NEURDB_PTNAS_DEVICE") or (
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

    # -- train phase ----------------------------------------------------------

    async def train(
        self,
        train_loader: StreamingDataSet,
        val_loader: StreamingDataSet,
        test_loader: StreamingDataSet,
        epoch: int,
        train_batch_num: int,
        eva_batch_num: int,
        test_batch_num: int,
        feature_names: List[str],
        target_name: str,
    ):
        log = self._logger.bind(task="train")
        start = time.time()

        rows: List[List] = []
        labels: List = []
        batch_idx = -1
        async for batch in train_loader:
            batch_idx += 1
            rows.extend(batch["value"])
            labels.extend(batch["y"])
            if batch_idx + 1 == train_batch_num:
                break
        await self._drain(val_loader, eva_batch_num)
        await self._drain(test_loader, test_batch_num)
        t_collect = time.time() - start

        rows, labels, n_prediction_only = split_labelled(rows, labels)
        if not rows:
            raise ValueError("pTNAS training set is empty: every row has a NULL target")

        feat_df = pd.DataFrame(rows, columns=feature_names)
        log.info(
            "training rows collected",
            n_labelled=len(feat_df),
            n_prediction_only=n_prediction_only,
            n_features=len(feature_names),
            task_type=self._task_type,
            search_budget=self._search_budget,
        )

        stateful = StatefulPTNAS(
            target_col=target_name,
            task_type=self._task_type,
            feature_names=feature_names,
            stype_hints=self._stype_hints,
            id_cols=self._id_cols,
            device=self._device(),
            search_budget=self._search_budget,
            log=lambda msg, **kw: log.info(msg, **kw),
        )
        # search + training is CPU/GPU bound: keep the event loop responsive
        await asyncio.get_running_loop().run_in_executor(
            None, stateful.fit, feat_df, labels
        )
        self._model = stateful

        total = time.time() - start
        log.info("search and training done", total_s=round(total, 2), **stateful.report)
        record_stage(
            "ptnas",
            "train",
            collect_s=t_collect,
            total_s=total,
            n_labelled=len(feat_df),
            n_prediction_only=n_prediction_only,
            **stateful.report,
        )

    async def _drain(self, loader: StreamingDataSet, n: int):
        if not n:
            return
        idx = -1
        async for _ in loader:
            idx += 1
            if idx + 1 == n:
                break

    # -- inference phase ------------------------------------------------------

    async def inference(
        self,
        data_loader: StreamingDataSet,
        inf_batch_num: int,
        feature_names: List[str],
        target_name: str,
        session_id: str,
    ):
        log = self._logger.bind(task="inference")
        stateful: StatefulPTNAS = self._model
        if not isinstance(stateful, StatefulPTNAS):
            raise RuntimeError(
                "pTNAS inference requires a trained model; none was loaded "
                "(model_id not found in session_store)."
            )

        start = time.time()
        all_preds: List[List[float]] = []
        n_rows = 0
        batch_idx = -1
        async for batch in data_loader:
            batch_idx += 1
            feat_df = pd.DataFrame(batch["value"], columns=feature_names)
            preds = (
                np.asarray(stateful.predict_batch(feat_df), dtype=float)
                .ravel()
                .tolist()
            )
            all_preds.append(preds)
            n_rows += len(preds)
            asyncio.create_task(
                WebsocketSender.send(
                    InferenceResultResponse(session_id, [preds]).to_json()
                )
            )
            if batch_idx + 1 == inf_batch_num:
                break

        elapsed = time.time() - start
        log.info(
            "inference end",
            batches=batch_idx + 1,
            n=n_rows,
            elapsed_s=round(elapsed, 2),
        )
        record_stage("ptnas", "inference", n=n_rows, total_s=elapsed)
        return all_preds
