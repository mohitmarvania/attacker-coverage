"""What every run records about itself: job, node, config checksums and package versions."""

import datetime
import hashlib
import json
import os
import socket
from importlib.metadata import version
from pathlib import Path

PACKAGES = ("agentdojo", "vllm", "openai", "torch", "transformers")
PROVENANCE_FILE = "provenance.jsonl"


def run_provenance(config_paths: list[Path], extra: dict) -> dict:
    """One record for this process: SLURM job and restart, node, config sha256 values and package versions."""
    return {
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "node": socket.gethostname(),
        "configs": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in config_paths},
        "packages": {name: version(name) for name in PACKAGES},
        **extra,
    }


def append_provenance(out_dir: Path, record: dict) -> None:
    """Add a line to the folder's provenance log; a restarted job adds another line."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / PROVENANCE_FILE).open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
