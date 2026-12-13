#!/bin/bash
# Verify model copies already on disk against published sha256 values. Read-only, CPU
# only, no network and no token: every model in the config must have download: false.
#
# Submit from the project folder:
#   sbatch --partition="$CPU_PARTITION" --qos="$CPU_QOS" slurm/verify_models.sh <config.yaml>

# Cluster settings. This job needs no GPU. Give a CPU partition and QOS on the command
# line (--partition, --qos, and --account if needed), or through SBATCH_PARTITION,
# SBATCH_QOS and SBATCH_ACCOUNT. Paths and modules come from scripts/project_env.sh
# (see scripts/site_env.example.sh).

#SBATCH --job-name=verify_models
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/downloads/logs/%x_%j.out
#SBATCH --error=artifacts/downloads/logs/%x_%j.out

set -eo pipefail

CONFIG="$1"
PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR"
source scripts/project_env.sh
export HOME="$PROJECT_DIR/.home"
mkdir -p "$HOME"

if grep -q "download: true" "$CONFIG"; then
    echo "refusing to run: $CONFIG asks for a download" >&2
    exit 2
fi

RUN_DIR="$PROJECT_DIR/artifacts/downloads/verify_${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR/code"
cp scripts/download_models.py scripts/project_env.sh slurm/verify_models.sh "$CONFIG" "$RUN_DIR/code/"
echo "job_id=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION node=$(hostname) cpus=$SLURM_CPUS_PER_TASK gpus=none start=$(date -Is)" > "$RUN_DIR/run_info.txt"

python scripts/download_models.py --config "$CONFIG" --out "$RUN_DIR" --workers "$SLURM_CPUS_PER_TASK"
echo "end=$(date -Is)" >> "$RUN_DIR/run_info.txt"
