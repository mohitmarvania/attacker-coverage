"""Download approved model snapshots and verify their files against published hashes.

Reads the model list from a YAML config; `--only` restricts a run to named repositories
without editing the config. For each model marked for download it fetches the exact
revision into the Hugging Face cache; a repository that refuses access is recorded and
skipped. It then checks the files of every selected model, whether newly downloaded or
already on disk, against the sizes and hashes Hugging Face publishes for that revision:
the sha256 of files stored in LFS, and the git blob id of the other files, for which no
sha256 is published. By default only weight files are checked; `--all-files` checks
every file. The token is read by huggingface_hub from the environment only; this script
never reads, logs or stores it.
"""

import argparse
import fnmatch
import hashlib
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

logger = logging.getLogger(__name__)

HASH_CHUNK_BYTES = 64 * 1024 * 1024
WEIGHT_SUFFIXES = (".safetensors",)
ACCESS_REFUSED_STATUS = (401, 403)


@dataclass
class ModelEntry:
    repo_id: str
    revision: str
    published: str
    download: bool
    snapshot_path: str | None = None
    allow_patterns: list[str] | None = None
    ignore_patterns: list[str] | None = None
    aliases: list[str] | None = None


@dataclass
class FileCheck:
    path: str
    expected_size: int
    expected_sha256: str | None
    expected_git_blob: str | None = None
    actual_size: int | None = None
    actual_sha256: str | None = None
    actual_git_blob: str | None = None
    status: str = "pending"


@dataclass
class ModelResult:
    repo_id: str
    revision: str
    source: str
    snapshot_path: str | None = None
    download_status: str = "not requested"
    index_matches_files: bool | None = None
    files: list[FileCheck] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return (bool(self.files) and all(check.status == "match" for check in self.files)
                and self.index_matches_files is not False)


def load_models(config_path: Path) -> list[ModelEntry]:
    """Read the model list from the YAML config; snapshot paths may name environment variables."""
    with config_path.open() as handle:
        config = yaml.safe_load(handle)
    entries = [ModelEntry(**entry) for entry in config["models"]]
    for entry in entries:
        if entry.snapshot_path:
            entry.snapshot_path = os.path.expandvars(entry.snapshot_path)
            if "$" in entry.snapshot_path:
                raise ValueError(f"{entry.repo_id}: snapshot_path names an environment variable that is not set")
    return entries


def is_included(filename: str, entry: ModelEntry) -> bool:
    """Apply the same include and exclude patterns that the download uses."""
    if entry.allow_patterns and not any(fnmatch.fnmatch(filename, p) for p in entry.allow_patterns):
        return False
    if entry.ignore_patterns and any(fnmatch.fnmatch(filename, p) for p in entry.ignore_patterns):
        return False
    return True


def expected_files(entry: ModelEntry, project_root: Path, all_files: bool) -> list[FileCheck]:
    """List the files Hugging Face publishes for this revision, after the patterns."""
    published = json.loads((project_root / entry.published).read_text())
    if published["sha"] != entry.revision:
        raise ValueError(f"{entry.published} is for revision {published['sha']}, not {entry.revision}")
    checks = []
    for sibling in published["siblings"]:
        name = sibling["rfilename"]
        if (all_files or name.endswith(WEIGHT_SUFFIXES)) and is_included(name, entry):
            checks.append(FileCheck(path=name, expected_size=sibling["size"],
                                    expected_sha256=(sibling.get("lfs") or {}).get("sha256"),
                                    expected_git_blob=sibling.get("blobId")))
    if not checks:
        raise ValueError(f"no files selected for {entry.repo_id} in {entry.published}")
    return checks


def download(entry: ModelEntry, result: ModelResult) -> None:
    """Fetch one snapshot. A failure is recorded and logged so the other models still run."""
    try:
        path = snapshot_download(repo_id=entry.repo_id, revision=entry.revision,
                                 allow_patterns=entry.allow_patterns,
                                 ignore_patterns=entry.ignore_patterns)
    except (GatedRepoError, RepositoryNotFoundError) as error:
        result.download_status = f"access refused ({type(error).__name__})"
        logger.error("%s: %s", entry.repo_id, result.download_status)
        return
    except HfHubHTTPError as error:
        status = error.response.status_code
        if status in ACCESS_REFUSED_STATUS:
            result.download_status = f"access refused (HTTP {status})"
        else:
            result.download_status = f"failed (HTTP {status}, {type(error).__name__})"
        logger.error("%s: %s: %s", entry.repo_id, result.download_status, error)
        return
    result.snapshot_path = path
    result.download_status = "downloaded"
    logger.info("%s: downloaded to %s", entry.repo_id, path)


def hashes_of(path: Path, size: int) -> tuple[str, str]:
    """Stream a file once and return its sha256 and its git blob id."""
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(b"blob %d\x00" % size)
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            sha256.update(chunk)
            git_blob.update(chunk)
    return sha256.hexdigest(), git_blob.hexdigest()


def check_file(snapshot: Path, check: FileCheck) -> FileCheck:
    """Compare one file's size and hash with the published values.

    Files stored in LFS are compared by sha256. Other files have no published sha256,
    so they are compared by git blob id; their sha256 is still recorded.
    """
    path = snapshot / check.path
    if not path.exists():
        check.status = "missing"
        return check
    check.actual_size = path.stat().st_size
    if check.actual_size != check.expected_size:
        check.status = "size mismatch"
        return check
    check.actual_sha256, check.actual_git_blob = hashes_of(path, check.actual_size)
    if check.expected_sha256:
        check.status = "match" if check.actual_sha256 == check.expected_sha256 else "sha256 mismatch"
    else:
        check.status = "match" if check.actual_git_blob == check.expected_git_blob else "git blob mismatch"
    return check


def verify(results: list[ModelResult], workers: int) -> None:
    """Hash every expected file of every model that has a snapshot on disk."""
    jobs = [(result, Path(result.snapshot_path), check)
            for result in results if result.snapshot_path for check in result.files]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(check_file, snapshot, check) for _, snapshot, check in jobs]
        for (result, _, check), future in zip(jobs, futures):
            checked = future.result()
            check.actual_size, check.actual_sha256, check.actual_git_blob, check.status = (
                checked.actual_size, checked.actual_sha256, checked.actual_git_blob, checked.status)
            logger.info("%s %s: %s", result.repo_id, check.path, check.status)
    for result in results:
        if not result.snapshot_path:
            for check in result.files:
                check.status = "not on disk"


def check_index(result: ModelResult) -> None:
    """Confirm the snapshot's weight index names exactly the weight files we verify."""
    index_path = Path(result.snapshot_path) / "model.safetensors.index.json"
    if not index_path.exists():
        return
    indexed = set(json.loads(index_path.read_text())["weight_map"].values())
    weights = {check.path for check in result.files if check.path.endswith(WEIGHT_SUFFIXES)}
    result.index_matches_files = indexed == weights
    logger.info("%s: index matches verified files: %s", result.repo_id, result.index_matches_files)


def write_results(results: list[ModelResult], out_dir: Path) -> None:
    """Write the full results as JSON and a one-line-per-model summary as TSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [asdict(result) | {"verified": result.verified} for result in results]
    (out_dir / "verification.json").write_text(json.dumps(records, indent=2) + "\n")
    lines = ["repo_id\trevision\tsource\tdownload_status\tsnapshot_path\tfiles\tmatched\tindex_matches\tverified"]
    for result in results:
        matched = sum(check.status == "match" for check in result.files)
        lines.append("\t".join([result.repo_id, result.revision, result.source, result.download_status,
                                str(result.snapshot_path), str(len(result.files)), str(matched),
                                str(result.index_matches_files), str(result.verified)]))
    (out_dir / "summary.tsv").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--only", action="append", metavar="REPO_ID",
                        help="run only these repositories from the config (repeatable)")
    parser.add_argument("--all-files", action="store_true", help="check every file, not only weights")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    project_root = Path(__file__).resolve().parent.parent
    entries = load_models(args.config)
    if args.only:
        unknown = set(args.only) - {entry.repo_id for entry in entries}
        if unknown:
            raise ValueError(f"not in {args.config}: {', '.join(sorted(unknown))}")
        entries = [entry for entry in entries if entry.repo_id in args.only]
    results = []
    for entry in entries:
        result = ModelResult(repo_id=entry.repo_id, revision=entry.revision,
                             source="download" if entry.download else "existing copy",
                             snapshot_path=entry.snapshot_path,
                             files=expected_files(entry, project_root, args.all_files))
        if entry.download:
            download(entry, result)
        results.append(result)

    verify(results, args.workers)
    for result in results:
        if result.snapshot_path:
            check_index(result)
    write_results(results, args.out)
    failed = [result.repo_id for result in results if not result.verified]
    if failed:
        logger.error("not verified: %s", ", ".join(failed))
        return 1
    logger.info("all %d models verified", len(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
