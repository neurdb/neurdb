"""Stateful pTNAS for the streaming engine path.

The DB engine streams a ``PREDICT ... TRAIN ptnas`` in two phases, as it does
for TabPFN:

1. **train phase**: the labelled rows arrive -> :meth:`StatefulPTNAS.fit` fits
   the type-aware preprocessor, splits a validation set off, runs the
   budgeted pTNAS search and trains the chosen architecture;
2. **inference phase**: rows to predict arrive in batches ->
   :meth:`StatefulPTNAS.predict_batch`.

Both physical PREDICT implementations share one preprocessor
(:class:`~neurdbrt.model.tabpfn.preprocess.TabularPreprocessor`), so they see
the same features: its numeric block becomes torch_frame numerical columns and
its categorical codes become torch_frame categorical columns.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from torch_frame import stype

from ..tabpfn.model import BINARY, REGRESSION
from ..tabpfn.preprocess import TabularPreprocessor
from .core.run import DEFAULT_TIME_BUDGET, predict, search_and_train
from .core.baselines import select_search_fn
from .core.table_data import TableData, TaskType


class StatefulPTNAS:
    def __init__(
        self,
        target_col: str,
        task_type: str = REGRESSION,
        *,
        feature_names: Optional[Sequence[str]] = None,
        stype_hints: Optional[Dict[str, str]] = None,
        id_cols: Sequence[str] = (),
        device: str = "cuda:0",
        search_budget: Optional[float] = None,
        space_name: str = "resnet",
        seed: int = 42,
        val_ratio: float = 0.2,
        log=lambda *a, **k: None,
    ):
        self.target_col = target_col
        self.task_type = task_type
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.device = device
        self.search_budget = float(search_budget or DEFAULT_TIME_BUDGET)
        self.space_name = space_name
        self.seed = seed
        self.val_ratio = val_ratio
        self._log = log

        self._pre = TabularPreprocessor(stype_hints=stype_hints, id_cols=id_cols)
        self._table: Optional[TableData] = None
        self._model = None
        self._cols: List[str] = []
        self._cat_cols: List[str] = []
        self.n_train = 0
        self.n_val = 0
        self.report: Dict = {}

    # -- train phase ----------------------------------------------------------

    def fit(self, feat_df: pd.DataFrame, y: Sequence) -> "StatefulPTNAS":
        t0 = time.time()
        y_arr = self._coerce_target(pd.Series(list(y))).to_numpy()
        context = feat_df.copy()
        context[self.target_col] = y_arr
        self._pre.fit(context, self.target_col)

        df = self._to_frame(feat_df)
        df[self.target_col] = y_arr

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(df))
        n_val = max(1, int(round(self.val_ratio * len(df))))
        val_df = df.iloc[perm[:n_val]].reset_index(drop=True)
        train_df = df.iloc[perm[n_val:]].reset_index(drop=True)

        col_to_stype = {c: stype.numerical for c in self._cols}
        col_to_stype.update({c: stype.categorical for c in self._cat_cols})
        # the target is numerical for both tasks: 0/1 labels stay 0/1
        col_to_stype[self.target_col] = stype.numerical

        self._table = TableData(
            train_df=train_df,
            val_df=val_df,
            test_df=val_df,  # unused: rows to predict come in the inference phase
            col_to_stype=col_to_stype,
            target_col=self.target_col,
            task_type=(
                TaskType.REGRESSION
                if self.task_type == REGRESSION
                else TaskType.BINARY_CLASSIFICATION
            ),
        )
        self._table.materilize()
        t_prep = time.time() - t0

        # experiment baselines can replace the search step (see core.baselines)
        out = select_search_fn(search_and_train)(
            self._table,
            space_name=self.space_name,
            given_time_budget=self.search_budget,
            device=self.device,
            seed=self.seed,
            log=self._log,
        )
        self._model = out["model"]
        self._is_regression = out["is_regression"]
        self.n_train, self.n_val = len(train_df), len(val_df)
        self.report = {
            "strategy": out.get("strategy", "ptnas"),
            "space": out.get("space", self.space_name),
            "filter_device": out.get("filter", {}).get("device"),
            "filter_workers": out.get("filter", {}).get("workers"),
            "n_scored": out.get("filter", {}).get("n_scored"),
            "n_failed": out.get("filter", {}).get("n_failed"),
            "arch": out["arch"],
            "best_val": out["best_val"],
            "search_budget_s": self.search_budget,
            "population": out["config"]["population"],
            "generations": out["config"]["generations"],
            "top_k": out["config"]["top_k"],
            "sh_epochs": out["sh_epochs"],
            "extra_epochs": out["extra_epochs"],
            "prep_s": t_prep,
            **out["timings"],
        }
        return self

    # -- inference phase ------------------------------------------------------

    def predict_batch(self, feat_df: pd.DataFrame) -> np.ndarray:
        if self._model is None or self._table is None:
            raise RuntimeError("StatefulPTNAS.predict_batch called before fit")
        return predict(
            self._model,
            self._table,
            self._to_frame(feat_df),
            is_regression=self._is_regression,
        )

    # -- helpers --------------------------------------------------------------

    def _to_frame(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        X = self._pre.transform(feat_df)
        names = list(self._pre._feature_names)
        cat_idx = set(self._pre._categorical_indices)
        self._cols = [n for i, n in enumerate(names) if i not in cat_idx]
        self._cat_cols = [n for i, n in enumerate(names) if i in cat_idx]
        df = pd.DataFrame(X, columns=names)
        for c in self._cat_cols:
            # category codes (-1 = unseen) as integers for torch_frame
            df[c] = df[c].astype(int)
        return df

    def _coerce_target(self, y: pd.Series) -> pd.Series:
        if self.task_type == REGRESSION:
            return pd.to_numeric(y, errors="coerce").astype(float)
        num = pd.to_numeric(y, errors="coerce")
        if num.notna().all():
            return num.astype(float)
        return y.astype("category").cat.codes.astype(float)

    @property
    def n_context(self) -> int:
        return self.n_train + self.n_val


__all__ = ["StatefulPTNAS", "BINARY", "REGRESSION"]
