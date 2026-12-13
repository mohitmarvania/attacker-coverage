# Site settings for scripts/project_env.sh and for submitting the SLURM examples.
# Copy this file to scripts/site_env.sh (not part of the repository) and fill it in.
# Source it in the shell you submit from as well, so sbatch sees the SBATCH_ values.

# Modules to load with `module load` (space separated); empty if none are needed.
ENV_MODULES=""
# Hugging Face home that holds the model snapshots under hub/.
MODEL_WEIGHTS_HOME="/path/to/model_weights"
# Download job only: a file that sets HF_TOKEN. Keep it outside the project folder.
HF_TOKEN_FILE="/path/to/hf_token.sh"
# Model search job only: the folder searched for existing model copies.
MODEL_SEARCH_ROOT="/path/to/search"

# Read by sbatch itself. Options given on the sbatch command line take precedence.
# GPU jobs (serve_and_run.sh, check_models.sh) need a GPU partition; the CPU jobs
# (download, verify, search) need a CPU partition, so pass --partition and --qos for those.
export SBATCH_PARTITION="gpu-partition"
export SBATCH_QOS="gpu-qos"
# export SBATCH_ACCOUNT="your-account"
# GPU type as it appears in your cluster's gres names, used as --gres=gpu:$GPU_TYPE:<count>.
GPU_TYPE="a100"
# Partition and QOS for the CPU-only jobs.
CPU_PARTITION="cpu-partition"
CPU_QOS="cpu-qos"
