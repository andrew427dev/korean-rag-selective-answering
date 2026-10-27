#!/usr/bin/env bash
set -euo pipefail
task_root="${1:?research root required}"
cd "$task_root"
export PYTHONPATH="$task_root/src"
export TMPDIR="$task_root/tmp"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
"$task_root/envs/hufs-rag/bin/python" -m unittest discover -s tests
