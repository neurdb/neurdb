# ptnas

The search-then-train implementation of `PREDICT`, next to the in-context
`tabpfn` one:

```sql
SET nr_search_budget = 10;   -- pTNAS search budget T_max, in seconds (0 = 10 s)
PREDICT VALUE OF y FROM t TRAIN ptnas ON a, b, c;
```

Rows whose target is NULL are only predicted; the rest form the training set,
of which 20 % (seed 42) is held out for successive halving and early stopping.
Features go through the same `TabularPreprocessor` as `tabpfn`.

- `core/` is pTNAS copied from github.com/NLGithubWP/pTNAS at commit `32e0225`
  (`src/proxies/ptproxy.py`, `src/search_space/{base,mlp,resnet}.py`,
  `src/search_algorithm/ea.py`, `src/model/base.py` -> `encoders.py`,
  `utils/table_data.py`, `scripts/ptnas_full.py`). Changes for NeurDB, marked
  `NeurDB` in the code: relative imports and a local `TaskType` instead of
  relbench; `TableData` keeps its materialized train dataset; a hard deadline
  in successive halving; `build_model` and `prepare_sample_batch_for_proxy`
  take a device; the EA scores a generation with one call when the evaluation
  function offers `evaluate_many`, and stops starting generations at a
  deadline; the search spaces name the choices the EA samples and mutates
  (`space_blocks`, `space_channels`). `core/run.py` is new: it chains the
  steps on an in-memory table.
- `filtering.py` runs the filtering phase on CPU workers: the EA stays the
  controller and hands each generation to a process pool shared by all
  searches, started when the AI engine starts. The proxy reads a mini-batch
  of real training rows (pTNAS feeds a tensor of ones), the same for every
  architecture. Each architecture is scored with its own seed, so the scores
  do not depend on the number of workers.
  The refinement phase and the final training run on the GPU.
- `stateful.py` / `builder.py` connect it to the engine's two-phase protocol.

Environment:
- `NEURDB_PTNAS_DEVICE`: device of the refinement phase and the final training
  (default `cuda:0` when available).
- `NEURDB_PTNAS_SPACE`: ResNet search space, `xlarge` (default; 2-6 residual
  blocks of width 32-256, 5,456 architectures) or `large` (2-4 blocks, 336).
- `NEURDB_PTNAS_FILTER_DEVICE`: `cpu` (default) or `search` (the original
  pTNAS filtering, on `NEURDB_PTNAS_DEVICE`).
- `NEURDB_PTNAS_FILTER_WORKERS`: CPU workers of the filtering phase (default 4;
  1 scores in the AI engine process). `NEURDB_PTNAS_FILTER_PREWARM=0` starts
  them at the first search instead of at start-up.
- `NEURDB_STAGE_LOG`: JSON-lines per-stage timings, shared with `tabpfn`.
