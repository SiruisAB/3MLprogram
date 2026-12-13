# -*- coding: utf-8 -*-
"""Command-line dispatcher for MeV-GeV co-spatiality workflows."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence


def add_cospatial_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--task",
        choices=("theory", "bayesian", "fullsample", "real-joint"),
        default="theory",
        help="Which co-spatiality workflow stage to execute.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for tables/figures/CSVs.")
    parser.add_argument("--root", type=Path, default=None, help="Workspace root containing GBM_data / results_pop_joint_v8.")
    parser.add_argument("--data-root", type=Path, default=None, help="LAT catalog root directory (for fullsample).")
    return parser


def cli_main_from_args(args: argparse.Namespace) -> int:
    if args.task == "theory":
        from . import theory

        theory.main(out_dir=args.out_dir)
        return 0
    if args.task == "bayesian":
        from . import bayesian

        bayesian.run_benchmarks_and_plot(out_dir=args.out_dir)
        return 0
    if args.task == "fullsample":
        from . import fullsample

        fullsample.main(out_dir=args.out_dir, root=args.root, data_root=args.data_root)
        return 0
    if args.task == "real-joint":
        from . import real_rsp_joint

        real_rsp_joint.main(out_dir=args.out_dir, root=args.root)
        return 0
    raise ValueError(f"Unsupported cospatial task: {args.task}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MeV-GeV prompt emission co-spatiality analysis toolkit")
    add_cospatial_arguments(parser)
    args = parser.parse_args(argv)
    return cli_main_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
