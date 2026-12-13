#!/bin/bash
# Download the approved model snapshots into MODEL_WEIGHTS_HOME and verify
# every weight file of every listed model against the published sha256 values.
# CPU only. The Hugging Face token is taken only from HF_TOKEN_FILE, sourced with
# shell tracing off, and reaches huggingface_hub only through HF_TOKEN.
#
# Submit from the project folder:
#   sbatch --partition="$CPU_PARTITION" --qos="$CPU_QOS" slurm/download_models.sh [options]
# Options are passed to scripts/download_models.py, for example
#   sbatch slurm/download_models.sh --only facebook/Meta-SecAlign-8B --all-files

# Cluster settings. This job needs no GPU. Give a CPU partition and QOS on the command
# line (--partition, --qos, and --account if needed), or through SBATCH_PARTITION,
# SBATCH_QOS and SBATCH_ACCOUNT. Paths and modules come from scripts/project_env.sh
# (see scripts/site_env.example.sh).

#SBATCH --job-name=download_models
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=artifacts/downloads/logs/%x_%j.out
#SBATCH --error=artifacts/downloads/logs/%x_%j.out

set -eo pipefail
set +x +v

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
CONFIG=configs/models.yaml

cd "$PROJECT_DIR"
source scripts/project_env.sh
# Where the weights go (a Hugging Face home) and the file that sets HF_TOKEN.
WEIGHTS_HOME="${MODEL_WEIGHTS_HOME:?set MODEL_WEIGHTS_HOME}"
TOKEN_FILE="${HF_TOKEN_FILE:?set HF_TOKEN_FILE}"

# Backstop for packages that write under the home folder regardless of other settings.
export HOME="$PROJECT_DIR/.home"
mkdir -p "$HOME"

# This job is the one place where downloads are allowed.
export HF_HOME="$WEIGHTS_HOME"
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_TELEMETRY=1

RUN_DIR="$PROJECT_DIR/artifacts/downloads/run_${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR/code"
cp scripts/download_models.py scripts/project_env.sh slurm/download_models.sh "$CONFIG" "$RUN_DIR/code/"
{
    echo "job_id=$SLURM_JOB_ID"
    echo "partition=$SLURM_JOB_PARTITION"
    echo "qos=${SLURM_JOB_QOS:-not reported}"
    echo "node=$(hostname)"
    echo "cpus=$SLURM_CPUS_PER_TASK"
    echo "gpus=none"
    echo "arguments=$*"
    echo "start=$(date -Is)"
    echo "huggingface_reachable_http_code=$(curl -s -o /dev/null -w '%{http_code}' https://huggingface.co/api/models/Qwen/Qwen3-8B || true)"
} > "$RUN_DIR/run_info.txt"

source "$TOKEN_FILE"
if [ -z "${HF_TOKEN:-}" ] && [ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]; then
    HF_TOKEN="$HUGGING_FACE_HUB_TOKEN"
fi
unset HUGGING_FACE_HUB_TOKEN
if [ -n "${HF_TOKEN:-}" ]; then
    export HF_TOKEN
    echo "token_variable_set=yes" >> "$RUN_DIR/run_info.txt"
else
    echo "token_variable_set=no" >> "$RUN_DIR/run_info.txt"
fi

set +e
python scripts/download_models.py --config "$CONFIG" --out "$RUN_DIR" --workers "$SLURM_CPUS_PER_TASK" "$@"
DOWNLOAD_EXIT=$?
set -e
echo "download_and_verify_exit=$DOWNLOAD_EXIT" >> "$RUN_DIR/run_info.txt"

# Leak check. The pattern comes from a process substitution fed by the printf builtin,
# so the token never appears on a command line. Only file names are written.
LEAK_REPORT="$RUN_DIR/token_leak_check.txt"
if [ -n "${HF_TOKEN:-}" ]; then
    set +e
    {
        grep -rlF -f <(printf '%s\n' "$HF_TOKEN") "$PROJECT_DIR"
        grep -rlF --exclude-dir=blobs -f <(printf '%s\n' "$HF_TOKEN") "$WEIGHTS_HOME"
    } > "$LEAK_REPORT.names"
    set -e
    {
        echo "searched: $PROJECT_DIR (all files, including this job's log so far), $WEIGHTS_HOME (except blob stores)"
        if [ -s "$LEAK_REPORT.names" ]; then
            echo "token found: yes"
            echo "files:"
            cat "$LEAK_REPORT.names"
        else
            echo "token found: no"
        fi
        for stored in "$WEIGHTS_HOME/token" "$WEIGHTS_HOME/stored_tokens" "$HOME/.cache/huggingface/token"; do
            if [ -e "$stored" ]; then echo "token file present: $stored"; fi
        done
    } > "$LEAK_REPORT"
    rm -f "$LEAK_REPORT.names"
else
    echo "token found: not checked, no token was set" > "$LEAK_REPORT"
fi
unset HF_TOKEN

echo "end=$(date -Is)" >> "$RUN_DIR/run_info.txt"
exit "$DOWNLOAD_EXIT"
