# Shared setup for GPU jobs, sourced by the job scripts in this folder.
# Sets the environment, makes the run folder artifacts/jobs/run_<job id>, records the
# job, node, GPUs and packages, and checks that PyTorch can use the GPUs. A requeued
# job keeps its job id and run folder; every record is appended or named by restart.
# Also defines start_server and stop_servers.
# The job control helpers (job_control.sh) are loaded first. A job submitted with
# TWIN_LOCK=<name> in its environment takes the twin lock .tmp/twin_locks/<name> and
# exits at once if its twin holds it.

# The project folder: the folder the job was submitted from, unless PROJECT_DIR is set.
PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
SERVING_CONFIG=configs/serving.yaml
cd "$PROJECT_DIR"
source slurm/job_control.sh

if [[ -n "${TWIN_LOCK:-}" ]]; then
    if ! claim_twin_lock "$PROJECT_DIR/.tmp/twin_locks/$TWIN_LOCK"; then
        echo "$(date -Is) job $SLURM_JOB_ID exits without running anything: its twin holds the lock"
        exit 0
    fi
fi
source scripts/project_env.sh
export HOME="$PROJECT_DIR/.home"
mkdir -p "$HOME"

RESTART="${SLURM_RESTART_COUNT:-0}"
RUN_DIR="$PROJECT_DIR/artifacts/jobs/run_${SLURM_JOB_ID}"
# Ports differ by job, so two of our jobs on one node do not share a port: each job's
# ports span less than 200, and the highest stays below Linux's ephemeral range (32768).
PORT_OFFSET=$(( (SLURM_JOB_ID % 120) * 200 ))
mkdir -p "$RUN_DIR"
mkdir -p "$RUN_DIR/code_restart${RESTART}"
cp -r src scripts slurm configs pyproject.toml "$RUN_DIR/code_restart${RESTART}/"
{
    echo "start=$(date -Is) restart_count=$RESTART"
    echo "job_id=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION qos=${SLURM_JOB_QOS:-not reported} node=$(hostname)"
    echo "slurm_cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-none} port_offset=$PORT_OFFSET"
} >> "$RUN_DIR/run_info.txt"
nvidia-smi > "$RUN_DIR/nvidia_smi_restart${RESTART}.txt"
pip freeze > "$RUN_DIR/pip_freeze_restart${RESTART}.txt"
python scripts/check_gpu.py --out "$RUN_DIR/gpu_check_restart${RESTART}.json"

IFS=, read -r -a JOB_GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
SERVER_PIDS=()

# start_server <model key> <position in the job's GPU list>
start_server() {
    CUDA_VISIBLE_DEVICES="${JOB_GPUS[$2]}" python scripts/start_server.py --serving-config "$SERVING_CONFIG" \
        --port-offset "$PORT_OFFSET" --model "$1" --run-dir "$RUN_DIR" >> "$RUN_DIR/server_$1.log" 2>&1 &
    SERVER_PIDS+=("$!")
}

stop_servers() {
    for pid in "${SERVER_PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${SERVER_PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    SERVER_PIDS=()
}
