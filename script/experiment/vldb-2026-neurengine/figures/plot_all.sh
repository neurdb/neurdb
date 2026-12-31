#!/usr/bin/env bash
# Redraw the five evaluation figures of the paper from the recorded results in
# ../neurengine and ../baselines. Needs neither a database nor a GPU.
#
# Usage:  bash plot_all.sh
#         PYTHON=/path/to/python bash plot_all.sh
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
export MPLBACKEND=Agg

for script in plot_scaling.py plot_ablation.py plot_throughput.py; do
  "$PYTHON" "$script"
done
"$PYTHON" unify_figsize.py   # pad the five figures to one common size
