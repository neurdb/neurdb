"""Shared conventions for typed, in-process PREDICT models.

``PREDICT`` is one logical operator with several physical implementations.
The *typed, in-process* ones receive the typed payload (label first, then the
features, TAB-separated, SQL NULL = empty field) and keep their fitted state
in the engine's process-local session store rather than in the model tables:

- ``tabpfn``: in-context tabular foundation model (no training);
- ``ptnas``:  budgeted architecture search, then training of the chosen model.

Both follow the same labelling rule: a row whose target is SQL NULL is a
*prediction-only* row. It is excluded from the context / training data and is
only scored in the inference phase. Callers therefore express a train/test
split in SQL by nulling the target of the rows to be predicted.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

TYPED_INPROCESS_MODELS = ("tabpfn", "ptnas")


def is_typed_inprocess(model_name: str) -> bool:
    return model_name in TYPED_INPROCESS_MODELS


def split_labelled(
    rows: Sequence[Sequence], labels: Sequence
) -> Tuple[List[Sequence], List, int]:
    """Keep only rows with a non-NULL label.

    Returns ``(rows, labels, n_prediction_only)``. A NULL label arrives as an
    empty field (``""``) in the typed payload.
    """
    kept_rows: List[Sequence] = []
    kept_labels: List = []
    for row, label in zip(rows, labels):
        if label is None or (isinstance(label, str) and label.strip() == ""):
            continue
        kept_rows.append(row)
        kept_labels.append(label)
    return kept_rows, kept_labels, len(rows) - len(kept_rows)


def record_stage(model: str, stage: str, **fields) -> None:
    """Append one JSON line of per-stage timing to ``$NEURDB_STAGE_LOG``.

    Used by experiment drivers to break a PREDICT's end-to-end time into its
    stages; a no-op when the variable is unset.
    """
    import json
    import os
    import time

    path = os.environ.get("NEURDB_STAGE_LOG")
    if not path:
        return
    rec = {"ts": time.time(), "model": model, "stage": stage, **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
