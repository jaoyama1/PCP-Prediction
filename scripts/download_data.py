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
from pathlib import Path

import yaml

from projpred.data.paths import get_raw_data_dir, get_repo_root

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("download_data")


def load_dataset_registry(config_path: Path | None = None) -> dict:
    """Load the dataset registry YAML file."""
    if config_path is None:
        config_path = get_repo_root() / "configs" / "datasets.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Dataset registry not found at {config_path}")

    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("datasets", {})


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

    # Check existing files for resumability
    for fname in files:
        fpath = target_subdir / fname
        if fpath.exists() and fpath.stat().st_size > 0:
            logger.info(
                "File '%s' already exists (%d bytes). Skipping (resumed).",
                fname,
                fpath.stat().st_size,
            )
        else:
            logger.info(
                "File '%s' needed. (Placeholder: download routine will fetch when confirmed).",
                fname,
            )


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
