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
  `utils/table_data.py`, `scripts/ptnas_full.py`). Only the imports changed
  (relative imports; a local `TaskType` instead of relbench), and `TableData`
  keeps its materialized train dataset. `core/run.py` is new: it chains the
  `ptnas_full` steps on an in-memory table.
- `stateful.py` / `builder.py` connect it to the engine's two-phase protocol.

Environment: `NEURDB_PTNAS_DEVICE` (default `cuda:0` when available),
`NEURDB_STAGE_LOG` (JSON-lines per-stage timings, shared with `tabpfn`).
