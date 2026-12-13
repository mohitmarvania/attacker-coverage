"""Classify model folders found on scratch against the published file lists of our models.

Input: the folder lists written by slurm/find_model_copies.sh. For every snapshot of a
Hugging Face style cache, and every plain model folder, it compares weight file names
and sizes (stat only, nothing is opened) with the files Hugging Face publishes for each
model in the config. A copy is complete only if every weight file in the model's index
is present with the published size. sha256 values are checked later, in the download job.
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

WEIGHT_SUFFIXES = (".safetensors",)


@dataclass
class CopyReport:
    folder: str
    repo_id: str
    revision_on_disk: str | None
    state: str
    missing_or_wrong: list[str]


def published_weights(published_path: Path) -> tuple[str, dict[str, int]]:
    """Return the revision and the name-to-size map of published weight files."""
    published = json.loads(published_path.read_text())
    sizes = {sibling["rfilename"]: sibling["size"] for sibling in published["siblings"]
             if sibling["rfilename"].endswith(WEIGHT_SUFFIXES)
             and not sibling["rfilename"].startswith(("original/", "metal/"))}
    return published["sha"], sizes


def cache_dir_repo_id(cache_dir: Path) -> str:
    """Turn models--org--name back into org/name."""
    return cache_dir.name.removeprefix("models--").replace("--", "/", 1)


def classify(folder: Path, revision: str | None, expected_revision: str,
             expected: dict[str, int], repo_id: str) -> CopyReport:
    """Compare one folder's weight files with the published list."""
    problems = []
    for name, size in expected.items():
        path = folder / name
        if not path.exists():
            problems.append(f"{name}: missing")
        elif path.stat().st_size != size:
            problems.append(f"{name}: size {path.stat().st_size}, published {size}")
    if problems:
        state = "partial or broken"
    elif revision is not None and revision != expected_revision:
        state = "complete, other revision"
    else:
        state = "complete, our revision" if revision == expected_revision else "complete, revision unknown"
    return CopyReport(str(folder), repo_id, revision, state, problems)


def check_cache_dirs(cache_dirs: list[Path], models: dict[str, dict]) -> list[CopyReport]:
    """Check every snapshot of every cache folder that belongs to one of our models."""
    reports = []
    for cache_dir in cache_dirs:
        repo_id = cache_dir_repo_id(cache_dir)
        model = models.get(repo_id.lower())
        if model is None:
            continue
        snapshots = sorted((cache_dir / "snapshots").glob("*")) if (cache_dir / "snapshots").is_dir() else []
        if not snapshots:
            reports.append(CopyReport(str(cache_dir), model["repo_id"], None, "no snapshots", []))
        for snapshot in snapshots:
            reports.append(classify(snapshot, snapshot.name, model["revision"], model["weights"], model["repo_id"]))
    return reports


def check_plain_dirs(plain_dirs: list[Path], models: list[dict]) -> list[CopyReport]:
    """Match a plain folder to a model when any weight file has a published name and size."""
    reports = []
    for folder in plain_dirs:
        on_disk = {path.name: path.stat().st_size for path in folder.glob("*.safetensors")}
        for model in models:
            if any(on_disk.get(name) == size for name, size in model["weights"].items()):
                reports.append(classify(folder, None, model["revision"], model["weights"], model["repo_id"]))
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--search-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    project_root = Path(__file__).resolve().parent.parent
    models = []
    models_by_name = {}
    for entry in yaml.safe_load(args.config.read_text())["models"]:
        revision, weights = published_weights(project_root / entry["published"])
        model = {"repo_id": entry["repo_id"], "revision": revision, "weights": weights}
        models.append(model)
        for name in [entry["repo_id"], *(entry.get("aliases") or [])]:
            models_by_name[name.lower()] = model

    cache_dirs = [Path(line) for line in (args.search_dir / "hf_cache_model_dirs.txt").read_text().splitlines()]
    plain_dirs = [Path(line) for line in (args.search_dir / "plain_model_dirs.txt").read_text().splitlines()]
    reports = check_cache_dirs(cache_dirs, models_by_name) + check_plain_dirs(plain_dirs, models)
    args.out.write_text(json.dumps([asdict(report) for report in reports], indent=2) + "\n")
    for report in reports:
        logger.info("%s | %s | %s | %s", report.repo_id, report.state, report.revision_on_disk, report.folder)


if __name__ == "__main__":
    main()
