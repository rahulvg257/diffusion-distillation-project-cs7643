"""Download and verify the Push-T demonstration replay buffer.

The buffer ``pusht_cchi_v7_replay.zarr`` ships inside ``pusht.zip`` released with
Diffusion Policy (Chi et al., 2023). The zip is streamed to a configurable data
directory, its SHA-256 is recorded in a sidecar file, and the archive is extracted
in place. A content hash of the extracted zarr directory is used for run manifests
so that a run can be tied to the exact dataset bytes it was trained on.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi

logger = logging.getLogger(__name__)

PUSHT_ZIP_URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
ZIP_NAME = "pusht.zip"
ZARR_NAME = "pusht_cchi_v7_replay.zarr"
ZIP_SHA256_SIDECAR = "pusht.zip.sha256"
DOWNLOAD_CHUNK_BYTES = 1 << 20


def sha256_of_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a single file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_of_directory(root: Path) -> str:
    """Return a deterministic hex SHA-256 digest of a directory tree.

    The digest covers every regular file under ``root`` in sorted relative-path
    order, hashing the path (so that renames change the digest) followed by the
    file contents. Used for the zarr directory store, which is not a single file.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
                digest.update(chunk)
    return digest.hexdigest()


def find_zarr(data_dir: Path) -> Path | None:
    """Locate the replay buffer directory under ``data_dir`` if it exists."""
    direct = data_dir / ZARR_NAME
    if direct.is_dir():
        return direct
    matches = [p for p in data_dir.rglob(ZARR_NAME) if p.is_dir()]
    if not matches:
        return None
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple copies of {ZARR_NAME} under {data_dir}: {matches}"
        )
    return matches[0]


def _download(url: str, destination: Path) -> None:
    """Stream ``url`` to ``destination`` through a temporary file."""
    tmp = destination.with_suffix(destination.suffix + ".part")
    logger.info("Downloading %s -> %s", url, destination)
    # certifi supplies the CA bundle; python.org macOS builds ship without one.
    context = ssl.create_default_context(cafile=certifi.where())
    with (
        urllib.request.urlopen(url, context=context) as response,
        tmp.open("wb") as handle,
    ):
        shutil.copyfileobj(response, handle, length=DOWNLOAD_CHUNK_BYTES)
    tmp.replace(destination)


def download_pusht(data_dir: Path, force: bool = False) -> Path:
    """Ensure the Push-T replay buffer is present under ``data_dir``.

    Returns the path to ``pusht_cchi_v7_replay.zarr``. If the zarr directory already
    exists and ``force`` is false, nothing is downloaded. Otherwise the zip is fetched,
    its SHA-256 written to ``pusht.zip.sha256`` and the archive extracted into
    ``data_dir``.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    existing = find_zarr(data_dir)
    if existing is not None and not force:
        logger.info("Replay buffer already present at %s", existing)
        return existing

    zip_path = data_dir / ZIP_NAME
    if force or not zip_path.is_file():
        _download(PUSHT_ZIP_URL, zip_path)
    zip_sha = sha256_of_file(zip_path)
    (data_dir / ZIP_SHA256_SIDECAR).write_text(f"{zip_sha}  {ZIP_NAME}\n")
    logger.info("SHA-256(%s) = %s", ZIP_NAME, zip_sha)

    logger.info("Extracting %s", zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir)
    extracted = find_zarr(data_dir)
    if extracted is None:
        raise RuntimeError(f"{ZARR_NAME} not found after extracting {zip_path}")
    logger.info("Replay buffer extracted to %s", extracted)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory that receives pusht.zip and the extracted zarr store.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if the store exists."
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    zarr_path = download_pusht(args.data_dir, force=args.force)
    logger.info("Dataset directory hash: %s", sha256_of_directory(zarr_path))


if __name__ == "__main__":
    main()
