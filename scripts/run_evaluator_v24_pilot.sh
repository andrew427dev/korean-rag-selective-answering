#!/usr/bin/env bash
set -euo pipefail
task_root="${1:?research root required}"
cd "$task_root"
export PYTHONPATH="$task_root/src"
export TMPDIR="$task_root/tmp"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
"$task_root/envs/hufs-rag/bin/python" -m unittest discover -s tests > "$task_root/diagnostics/v24-school-pilot-tests-20261027.log" 2>&1
"$task_root/envs/hufs-rag/bin/python" "$task_root/scripts/pilot_evaluator_v24.py" --root "$task_root" --output runs/evaluator-pilot-v24-r1 --preflight diagnostics/evaluator-v24-attempt1 --prompt-set evaluator_prompts_v24_r1
