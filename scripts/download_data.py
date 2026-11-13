#!/usr/bin/env python3
"""Dataset download manager for PCP-Prediction.

Safely fetches raw datasets registered in configs/datasets.yaml.
Refuses to execute without the explicit `--confirm` flag to prevent
accidental large downloads and network consumption.
"""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.request
from pathlib import Path

import yaml

from projpred.data.paths import get_raw_data_dir, get_repo_root

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("download_data")

# Hard safety threshold: refuse downloads > 1 GB without prior confirmation
MAX_ALLOWED_DOWNLOAD_BYTES = 1024 * 1024 * 1024  # 1 GB


def load_dataset_registry(config_path: Path | None = None) -> dict:
    """Load the dataset registry YAML file."""
    if config_path is None:
        config_path = get_repo_root() / "configs" / "datasets.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Dataset registry not found at {config_path}")

    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("datasets", {})


def _download_file(url: str, dest_path: Path) -> None:
    """Download a file with streaming and size verification."""
    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PCP-Prediction/0.1.0"},
    )

    with urllib.request.urlopen(req) as response:
        content_length = response.headers.get("Content-Length")
        total_size = int(content_length) if content_length else None

        if total_size is not None and total_size > MAX_ALLOWED_DOWNLOAD_BYTES:
            raise RuntimeError(
                f"File size ({total_size / (1024**3):.2f} GB) exceeds safety limit of 1 GB. "
                "Explicit confirmation required before proceeding."
            )

        logger.info(
            "Downloading '%s' (%s MB)...",
            dest_path.name,
            f"{total_size / (1024 * 1024):.1f}" if total_size else "unknown",
        )

        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB chunks
        with open(temp_path, "wb") as f_out:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f_out.write(chunk)
                downloaded += len(chunk)

    temp_path.replace(dest_path)
    logger.info(
        "Successfully downloaded '%s' (%d bytes).", dest_path.name, dest_path.stat().st_size
    )


def download_dataset(
    dataset_id: str,
    meta: dict,
    dest_dir: Path,
    dry_run: bool = False,
) -> None:
    """Download a single registered dataset with resumability checks."""
    name = meta.get("name", dataset_id)
    accession = meta.get("accession", "N/A")
    urls = meta.get("urls", {})
    files = meta.get("files", [])

    logger.info("==================================================")
    logger.info("Dataset: %s (%s)", name, dataset_id)
    logger.info("Accession: %s", accession)
    logger.info("Target directory: %s", dest_dir)

    target_subdir = dest_dir / dataset_id
    target_subdir.mkdir(parents=True, exist_ok=True)

    if "[UNVERIFIED]" in str(accession):
        logger.warning(
            "Accession for '%s' is marked [UNVERIFIED]. Please verify primary sources before relying on this data.",
            dataset_id,
        )

    if dry_run:
        logger.info("[DRY RUN] Would inspect URLs: %s", urls)
        logger.info("[DRY RUN] Would download files: %s", files)
        return

    # Check existing files for resumability and download missing ones
    for fname in files:
        fpath = target_subdir / fname
        file_url = urls.get(fname)

        if fpath.exists() and fpath.stat().st_size > 0:
            logger.info(
                "File '%s' already exists (%d bytes). Skipping (resumed).",
                fname,
                fpath.stat().st_size,
            )
            continue

        if not file_url:
            logger.warning(
                "No download URL configured for file '%s' in dataset '%s'.",
                fname,
                dataset_id,
            )
            continue

        _download_file(file_url, fpath)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify single-cell datasets for PCP-Prediction."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="merge_seq",
        help="Dataset identifier to download (e.g. 'merge_seq', 'spider_seq', 'all')",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Safety flag: Explicitly confirm that you intend to proceed with downloading data.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate the download process and log plan without fetching any files.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to custom datasets.yaml config file.",
    )

    args = parser.parse_args()

    # Hard safety check: refuse to run without --confirm (unless --dry-run)
    if not args.confirm and not args.dry_run:
        logger.error(
            "REFUSING TO DOWNLOAD: The '--confirm' flag was not passed.\n"
            "This safety guard prevents accidental large downloads and network saturation.\n"
            "Usage: python scripts/download_data.py --dataset %s --confirm",
            args.dataset,
        )
        return 1

    try:
        registry = load_dataset_registry(args.config)
    except Exception as e:
        logger.error("Failed to load dataset registry: %s", e)
        return 1

    raw_dir = get_raw_data_dir()
    logger.info("Using raw data directory: %s", raw_dir)

    targets = list(registry.keys()) if args.dataset == "all" else [args.dataset]

    for target in targets:
        if target not in registry:
            logger.error("Unknown dataset '%s'. Available: %s", target, list(registry.keys()))
            return 1
        download_dataset(target, registry[target], raw_dir, dry_run=args.dry_run)

    logger.info("Download routine completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
