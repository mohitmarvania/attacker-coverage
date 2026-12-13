#!/bin/bash
# Serve one or more models with vLLM, one per GPU, run a command against them, then
# stop the servers. Servers bind to 127.0.0.1 only. Safe to requeue: the commands we
# run skip work already logged.
#
# Submit from the project folder with one 80 GB GPU per model, for example:
#   sbatch --gres=gpu:$GPU_TYPE:2 slurm/serve_and_run.sh "llama-3.1-8b-instruct meta-secalign-8b" \
#       python scripts/run_defender_checks.py --config configs/pilot.yaml
# The first argument lists model keys from configs/serving.yaml; the rest is the command.
# The command gets RUN_DIR and PORT_OFFSET in its environment.
#
# Startup check. wait_for_servers.py waits until every server is up
# and then sends each one short request; if any fails, the job stops before the command
# runs. The run commands (run_headroom.py, run_overlap.py) then read every log they will
# resume before their first request, and stop with the reason if one cannot be read. A
# fault therefore ends the job within minutes of its start, at the cost of loading the
# models once.
#
# Ten minutes before the time limit SLURM sends USR1 to this shell (--signal below),
# which passes it to the command so it can stop starting new work and exit cleanly.
# Twin jobs (the same work queued in two partitions) are submitted with
# --export=ALL,TWIN_LOCK=<name>; only the first of them to start runs. Both are
# described in job_control.sh.

# Cluster settings. Partition, QOS and account are not set here: sbatch reads them from
# SBATCH_PARTITION, SBATCH_QOS and SBATCH_ACCOUNT, or from --partition, --qos and
# --account on its command line. GPU_TYPE is the GPU name in the cluster's gres list.
# Paths and modules come from scripts/project_env.sh (see scripts/site_env.example.sh).

#SBATCH --job-name=serve_and_run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=artifacts/jobs/%x_%j.out
#SBATCH --error=artifacts/jobs/%x_%j.out

set -eo pipefail
MODEL_KEYS="$1"
shift
source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/slurm/job_setup.sh"
echo "models=$MODEL_KEYS command=$*" >> "$RUN_DIR/run_info.txt"
trap stop_servers EXIT

position=0
for key in $MODEL_KEYS; do
    start_server "$key" "$position"
    position=$((position + 1))
done
python scripts/wait_for_servers.py --serving-config "$SERVING_CONFIG" --port-offset "$PORT_OFFSET" \
    --models $MODEL_KEYS --pids "${SERVER_PIDS[@]}"
echo "servers_answered=$(date -Is)" >> "$RUN_DIR/run_info.txt"

export RUN_DIR PORT_OFFSET
set +e
run_with_early_stop "$@"
COMMAND_EXIT=$?
set -e
echo "end=$(date -Is) restart_count=$RESTART command_exit=$COMMAND_EXIT" >> "$RUN_DIR/run_info.txt"
exit "$COMMAND_EXIT"
