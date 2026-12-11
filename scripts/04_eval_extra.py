#!/usr/bin/env python3
"""Stage 4: Evaluate extra SVD variants (svd_centered, svd_sample10, svd_droptop) on bge-base."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from svdrag.experiments import load_config, run_eval_extra_stage, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 4: Evaluate extra SVD variants on bge-base."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use synthetic smoke data and write outputs to results_smoke/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute extra evaluation even if outputs already exist.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(verbose=args.verbose)
    cfg = load_config(args.config)
    run_eval_extra_stage(cfg, smoke=args.smoke, force=args.force)


if __name__ == "__main__":
    main()
