"""Record the GPU, driver and PyTorch build, and fail if PyTorch cannot compute on the GPU."""

import argparse
import json
import subprocess
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    query = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout.splitlines()
    record = {"gpus": query.strip().splitlines(),
              "nvidia_smi_header": next((line.strip() for line in header if "CUDA Version" in line), None),
              "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
              "cuda_available": torch.cuda.is_available()}
    if record["cuda_available"]:
        record["device_names"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        matrix = torch.ones((256, 256), device="cuda")
        record["matmul_check"] = float((matrix @ matrix).sum().item()) == 256.0 ** 3
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    if not record["cuda_available"] or not record.get("matmul_check"):
        raise SystemExit(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) cannot use the GPU here: {record}")


if __name__ == "__main__":
    main()
