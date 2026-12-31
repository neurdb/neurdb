"""One call for pTNAS-Full: budgeted search, then final training, then predict.

``search_and_train`` runs the same steps as ``ptnas_full.main`` (pTProxy-scored
evolutionary filtering -> successive halving -> warm-started final training)
on an in-memory :class:`TableData` instead of a dataset directory, and returns
the trained model with per-stage wall-clock times. It reuses the functions of
``ptnas_full`` unchanged; only the module-level ``device`` is set here.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch_frame.data

from . import ptnas_full as pf
from .encoders import construct_stype_encoder_dict, default_stype_encoder_cls_kwargs
from .table_data import TableData, TaskType

# pTNAS default search-time budget (T_max), in seconds
DEFAULT_TIME_BUDGET = 10.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def search_and_train(
    table_data: TableData,
    *,
    space_name: str = "resnet",
    given_time_budget: Optional[float] = None,
    dataset_name: str = "",
    device: str = "cuda:0",
    seed: int = 42,
    mk_ratio: float = 60.0,
    sh_min_epochs: int = 1,
    sh_max_epochs: int = 50,
    eta: int = 3,
    final_epochs: int = 200,
    final_lr: float = 0.001,
    final_batch_size: int = 256,
    final_dropout: float = 0.2,
    final_max_batches: int = 20,
    final_early_stop: int = 10,
    log: Callable[..., None] = lambda *a, **k: None,
) -> Dict:
    """Search an architecture within ``given_time_budget`` and train it.

    ``table_data`` must already be materialized. Returns a dict with the
    trained ``model``, the chosen ``arch``, ``best_val``, the planner config
    and ``timings`` (seconds per stage).
    """
    dev = torch.device(device)
    pf.device = dev  # ptnas_full keeps the device as a module global
    pf.set_seed(seed)
    is_regression = table_data.task_type == TaskType.REGRESSION

    budget = float(given_time_budget or DEFAULT_TIME_BUDGET)
    cfg = pf.resolve_time_aware_search_hparams(
        budget,
        dataset_name=dataset_name,
        sh_min_epochs=sh_min_epochs,
        eta=eta,
        mk_ratio=mk_ratio,
    )
    log(
        "ptnas plan",
        budget_s=budget,
        space=space_name,
        population=cfg["population"],
        generations=cfg["generations"],
        top_k=cfg["top_k"],
        est_search_s=round(cfg["est_search_total_seconds"], 2),
    )

    # Step 1: pTProxy-scored evolutionary filtering
    t0 = time.time()
    deadline = t0 + budget  # the planner estimates the search time; the deadline enforces it
    x_encoded = pf.prepare_sample_batch_for_proxy(table_data, space_name, sample_size=256)
    stype_encoder_dict = construct_stype_encoder_dict(default_stype_encoder_cls_kwargs)
    selected = pf.full_ea_selection(
        space_name=space_name,
        table_data=table_data,
        sample_batch_x=x_encoded,
        col_stats=table_data.col_stats,
        col_names_dict=table_data.col_names_dict,
        stype_encoder_dict=stype_encoder_dict,
        out_channels=1,
        top_k=cfg["top_k"],
        population_size=cfg["population"],
        generations=cfg["generations"],
    )
    _sync(dev)
    t_filter = time.time() - t0

    # Step 2: successive halving over the top-k candidates
    t0 = time.time()
    if len(selected) == 1:  # tiny budget: nothing to halve, the proxy's pick is trained directly
        best_arch, best_val, best_state, sh_epochs = list(selected[0][0]), float("nan"), None, 0
    else:
        best_arch, best_val, best_state, sh_epochs = pf.successive_halving(
            selected_models=selected,
            space_name=space_name,
            table_data=table_data,
            is_regression=is_regression,
            max_epochs=sh_max_epochs,
            min_epochs=sh_min_epochs,
            eta=eta,
            train_batch_size=final_batch_size,
            dropout_prob=final_dropout,
            train_lr=final_lr,
            max_batches_per_epoch=final_max_batches,
            early_stop_patience=final_early_stop,
            deadline=deadline,
        )
    _sync(dev)
    t_refine = time.time() - t0

    # Step 3: warm-started final training of the winner
    t0 = time.time()
    model = pf.build_model(
        space_name=space_name,
        arch=best_arch,
        table_data=table_data,
        stype_encoder_dict=construct_stype_encoder_dict(default_stype_encoder_cls_kwargs),
        dropout_prob=final_dropout,
        out_channels=1,
    )
    if is_regression:
        pf.deactivate_dropout(model)
    if best_state is not None:
        model.load_state_dict(best_state)
    train_loader = torch_frame.data.DataLoader(
        table_data.train_tf, batch_size=final_batch_size, shuffle=True
    )
    val_loader = torch_frame.data.DataLoader(
        table_data.val_tf, batch_size=final_batch_size, shuffle=False
    )
    extra_epochs = max(0, final_epochs - sh_epochs)
    if extra_epochs > 0:
        model, _ = pf.train_model(
            model,
            train_loader,
            val_loader,
            is_regression,
            num_epochs=extra_epochs,
            lr=final_lr,
            max_batches_per_epoch=final_max_batches,
            early_stop_patience=final_early_stop,
        )
    _sync(dev)
    t_train = time.time() - t0

    return {
        "model": model,
        "arch": list(best_arch),
        "best_val": float(best_val),
        "is_regression": is_regression,
        "config": {k: v for k, v in cfg.items()},
        "timings": {
            "filter_s": t_filter,
            "refine_s": t_refine,
            "final_train_s": t_train,
        },
        "sh_epochs": int(sh_epochs),
        "extra_epochs": int(extra_epochs),
    }


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    table_data: TableData,
    df: pd.DataFrame,
    *,
    is_regression: bool,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predict ``df`` (feature columns only) with the train-set column stats.

    Regression returns the raw output; binary classification returns the
    positive-class probability (sigmoid), as ``ptnas_full.test`` does.
    """
    tf = table_data._train_dataset.convert_to_tensor_frame(df)
    loader = torch_frame.data.DataLoader(tf, batch_size=batch_size, shuffle=False)
    model.eval()
    outs = []
    for batch in loader:
        out = model(batch.to(pf.device))
        out = out.view(-1) if out.size(1) == 1 else out
        outs.append(out.detach().cpu())
    pred = torch.cat(outs, dim=0) if outs else torch.empty(0)
    if not is_regression:
        pred = torch.sigmoid(pred)
    return pred.numpy()
