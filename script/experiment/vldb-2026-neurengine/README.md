# NeurEngine experiments (VLDB 2026)

Code, recorded results and figures for
[Towards Effective Orchestration of AI×DB Workloads](https://arxiv.org/abs/2603.03772).

- `figures/`: plot scripts and figures
- `neurengine/`: our system (`sql/`, run scripts, `results/`)
- `baselines/`: LOTUS and Palimpzest, and the results of the three-system comparison
- `dataset/`: scripts to load and scale the dataset

## Redraw the figures

No database or GPU needed.

```bash
cd script/experiment/vldb-2026-neurengine/figures
pip install -r requirements.txt
bash plot_all.sh
```

| Figure | Output | Results | Experiment |
|---|---|---|---|
| (a) Data scalability | `scaling_e2e` | `baselines/results/scaling/` | `baselines/run_scaling.sh` |
| (b) Memory footprint | `scaling_memory` | `baselines/results/scaling/` | `baselines/measure_scaling_memory.sh` |
| (c) Execution breakdown | `ablation_e2e` | `neurengine/results/` | `neurengine/run_ablation.sh` |
| (d) AI-engine scalability | `throughput_combined` | `neurengine/results/` | `neurengine/run_throughput.sh` |
| (e) Plan reordering | `predict_per_horizon` | `neurengine/results/` | `neurengine/run_ablation.sh` |

## Run the experiments

We used 8 RTX 3090 GPUs, 48 CPU threads and 128 GB RAM, with NeurDB at commit `ae2678d9`.

1. Start NeurDB with `bash build.sh` from the repository root. The scripts expect its default
   container name `neurdb_dev` and path `/code/neurdb-dev`.

2. Download the [RelBench](https://relbench.stanford.edu) Avito dataset and load it:

   ```bash
   cd script/experiment/vldb-2026-neurengine
   mkdir -p dataset/rel-avito-db && cd dataset/rel-avito-db
   curl -O https://relbench.stanford.edu/download/rel-avito/db.zip && unzip -q db.zip && cd ../..
   pip install duckdb && python dataset/load_avito.py

   PSQL="docker exec -i neurdb_dev /code/neurdb-dev/build/psql/bin/psql -h 0.0.0.0 -U neurdb"
   DATA=/code/neurdb-dev/script/experiment/vldb-2026-neurengine/dataset/rel-avito-db
   $PSQL -d neurdb -c 'CREATE DATABASE avito;'
   $PSQL -d avito -f $DATA/avito_schema.sql -f $DATA/avito_copy.sql
   ```

3. Register the AI engine:

   ```bash
   $PSQL -d avito <<'SQL'
   CREATE EXTENSION IF NOT EXISTS nr_pipeline;
   CREATE TABLE IF NOT EXISTS model (model_id SERIAL PRIMARY KEY, model_meta BYTEA);
   CREATE TABLE IF NOT EXISTS layer (model_id INT, layer_id INT, create_time TIMESTAMP, layer_data BYTEA);
   CREATE TABLE IF NOT EXISTS router (model_id INT, table_name TEXT, feature_columns TEXT, target_columns TEXT);
   DELETE FROM pg_catalog.nr_aiengine;
   SELECT insert_ai_engine('127.0.0.1', 8090);
   SQL
   ```

4. Run the experiments. The baselines connect to NeurDB from the host, so allow this in `postgresql.conf` and `pg_hba.conf`.

   ```bash
   bash neurengine/run_tasks.sh                  # the full workload once
   bash neurengine/run_ablation.sh               # (c), (e)
   bash baselines/setup_envs.sh                  # install LOTUS and Palimpzest
   bash dataset/build_scaled_dbs.sh              # 0.1×, 0.5× and 4× data
   bash baselines/run_scaling.sh                 # (a)
   bash baselines/measure_scaling_memory.sh      # (b)
   bash neurengine/run_throughput.sh             # (d), run last: it registers 8 AI engines
   ```
