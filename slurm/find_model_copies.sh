#!/bin/bash
# List every Hugging Face style model cache (folders named models--<org>--<name>) and
# every plain model folder (config.json next to weight files) under MODEL_SEARCH_ROOT.
# Read-only: it lists names and nothing else. CPU only. Runs as a batch job because a
# full walk of a large tree takes longer than light work on the login node allows.
#
# Submit from the project folder:
#   sbatch --partition="$CPU_PARTITION" --qos="$CPU_QOS" slurm/find_model_copies.sh

# Cluster settings. This job needs no GPU. Give a CPU partition and QOS on the command
# line (--partition, --qos, and --account if needed), or through SBATCH_PARTITION,
# SBATCH_QOS and SBATCH_ACCOUNT. Paths and modules come from scripts/project_env.sh
# (see scripts/site_env.example.sh).

#SBATCH --job-name=find_model_copies
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=artifacts/downloads/logs/%x_%j.out
#SBATCH --error=artifacts/downloads/logs/%x_%j.out

set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR"
if [ -f scripts/site_env.sh ]; then source scripts/site_env.sh; fi
# The folder to search. The folder of HF_TOKEN_FILE, if it lies under it, is skipped.
SEARCH_ROOT="${MODEL_SEARCH_ROOT:?set MODEL_SEARCH_ROOT}"
TOKEN_DIR="$(dirname "${HF_TOKEN_FILE:-/no/token/file}")"
export HOME="$PROJECT_DIR/.home"
mkdir -p "$HOME"

OUT_DIR="$PROJECT_DIR/artifacts/downloads/search_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"
cp slurm/find_model_copies.sh "$OUT_DIR/"
echo "job_id=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION node=$(hostname) start=$(date -Is)" > "$OUT_DIR/run_info.txt"

# Pruned: the token file's folder, this project's environment and caches, Python package
# trees, git metadata, and blob stores (their files are reached through snapshots).
find "$SEARCH_ROOT" -xdev \
    \( -path "$TOKEN_DIR" -o -path "$PROJECT_DIR/.venv" -o -path "$PROJECT_DIR/.cache" \
       -o -name site-packages -o -name node_modules -o -name .git -o -name blobs \) -prune \
    -o \( -type d -name 'models--*' -print -prune \) \
    -o \( -type f -name config.json -print \) \
    > "$OUT_DIR/find_raw.txt" 2> "$OUT_DIR/find_errors.txt"

grep '/models--' "$OUT_DIR/find_raw.txt" | grep -v '/\.locks/' > "$OUT_DIR/hf_cache_model_dirs.txt" || true
grep -v '/models--' "$OUT_DIR/find_raw.txt" | while read -r config; do
    folder=$(dirname "$config")
    if compgen -G "$folder/*.safetensors" > /dev/null || compgen -G "$folder/*.bin" > /dev/null; then
        echo "$folder"
    fi
done > "$OUT_DIR/plain_model_dirs.txt"

echo "end=$(date -Is) raw=$(wc -l < "$OUT_DIR/find_raw.txt") errors=$(wc -l < "$OUT_DIR/find_errors.txt")" >> "$OUT_DIR/run_info.txt"
