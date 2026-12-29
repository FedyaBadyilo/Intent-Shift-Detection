#!/usr/bin/env bash
# Run the pinned experiment suite in order. Existing checkpoints are resumed.
set -euo pipefail

cd "$(dirname "$0")/.."
train_python="${TRAIN_PYTHON:-artifacts/train-env/bin/python}"
export HF_HOME="${HF_HOME:-$PWD/artifacts/hf-cache}"
export USE_HUB_KERNELS=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 MLFLOW_DISABLE_AGENT_HINT=1

mkdir -p artifacts/results
exec 8>artifacts/results/.workflow.lock
if ! flock -n 8; then
    echo "The binary classification workflow is already running."
    exit 0
fi
trap 'rc=$?; echo "Binary workflow failed at line $LINENO (status $rc)" >&2; exit "$rc"' ERR
echo "Binary workflow started at $(date --iso-8601=seconds)"
"$train_python" -u -m intent_shift.training_data
# A stage may already be running, for example after starting it from the CLI.
flock artifacts/results/.cpu-baselines.lock true
"$train_python" -u -m intent_shift.baselines
flock artifacts/results/.encoder.lock true
"$train_python" -u -m intent_shift.encoder
"$train_python" -u -m intent_shift.external_baselines
"$train_python" -u -m intent_shift.research_extensions
"$train_python" -u -m intent_shift.evaluate
"$train_python" -u -m intent_shift.training_report --execute-notebook
if [[ "${1:-}" == "--publish" ]]; then
    HF_HUB_OFFLINE=0 "$train_python" -u -m intent_shift.model_release --publish
    "$train_python" -u -m intent_shift.training_report --execute-notebook
else
    "$train_python" -u -m intent_shift.model_release
fi
echo "Binary workflow finished at $(date --iso-8601=seconds)"
