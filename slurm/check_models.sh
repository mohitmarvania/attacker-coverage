#!/bin/bash
# Gate 1, Part B, first GPU job: on one 80 GB GPU, start each model in turn, check that
# it answers, record what each needs, and stop it. Safe to requeue: a model whose check
# already passed is skipped.
#
#   sbatch --gres=gpu:$GPU_TYPE:1 slurm/check_models.sh
# Optional first argument: model keys to check (default: the five pilot models).

# Cluster settings. Partition, QOS and account are not set here: sbatch reads them from
# SBATCH_PARTITION, SBATCH_QOS and SBATCH_ACCOUNT, or from --partition, --qos and
# --account on its command line. GPU_TYPE is the GPU name in the cluster's gres list.
# Paths and modules come from scripts/project_env.sh (see scripts/site_env.example.sh).

#SBATCH --job-name=check_models
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=artifacts/jobs/%x_%j.out
#SBATCH --error=artifacts/jobs/%x_%j.out

set -eo pipefail
MODEL_KEYS="${1:-llama-3.1-8b-instruct meta-secalign-8b qwen3.8-27b gemma-4-26b-a4b-it gpt-oss-20b}"
source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/slurm/job_setup.sh"
echo "models=$MODEL_KEYS" >> "$RUN_DIR/run_info.txt"
trap stop_servers EXIT
OUT_DIR=artifacts/gate_1/model_checks

FAILED=0
for key in $MODEL_KEYS; do
    if python scripts/check_model.py --already-passed --model "$key" --out-dir "$OUT_DIR"; then
        echo "$key: check already passed, skipped" >> "$RUN_DIR/run_info.txt"
        continue
    fi
    start_server "$key" 0
    if python scripts/wait_for_servers.py --serving-config "$SERVING_CONFIG" --port-offset "$PORT_OFFSET" \
            --models "$key" --pids "${SERVER_PIDS[@]}" \
        && python scripts/check_model.py --config configs/pilot.yaml --serving-config "$SERVING_CONFIG" \
            --port-offset "$PORT_OFFSET" --model "$key" --run-dir "$RUN_DIR" --out-dir "$OUT_DIR"; then
        echo "$key: passed" >> "$RUN_DIR/run_info.txt"
    else
        echo "$key: FAILED" >> "$RUN_DIR/run_info.txt"
        FAILED=1
    fi
    stop_servers
done
echo "end=$(date -Is) restart_count=$RESTART failed=$FAILED" >> "$RUN_DIR/run_info.txt"
exit "$FAILED"
