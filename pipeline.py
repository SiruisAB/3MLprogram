# -*- coding: utf-8 -*-
"""单次分析入口，由 Web 工作台和项目对象复用。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from .config import GRBRunOverrides
from .session import session


def main(target_grbs=None, analysis_mode=None, result_root=None, summary_csv_name=None, session_log: bool = False,
         fixed_num_time_bins=None, run_overrides: Optional[GRBRunOverrides] = None):
    from .project import run_single_analysis

    owned_log_handle = None
    if session_log and session.log_file_handle is None:
        log_root = Path(result_root or session.result_root).expanduser()
        log_root.mkdir(parents=True, exist_ok=True)
        owned_log_handle = (log_root / "analysis_session.log").open("a", encoding="utf-8")
        session.log_file_handle = owned_log_handle

    try:
        return run_single_analysis(target_grbs=target_grbs, analysis_mode=analysis_mode, result_root=result_root,
                                   summary_csv_name=summary_csv_name, fixed_num_time_bins=fixed_num_time_bins,
                                   run_overrides=run_overrides)
    finally:
        if owned_log_handle is not None:
            owned_log_handle.close()
            session.log_file_handle = None


def _build_analysis_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fermi GBM/LAT single-GRB analysis")
    parser.add_argument("--grbs", nargs="+", default=None)
    parser.add_argument("--analysis-mode", choices=("gbm", "lat", "gbm+lat"), default="gbm+lat")
    parser.add_argument("--result-root", default=None)
    parser.add_argument("--summary-csv-name", default=None)
    parser.add_argument("--session-log", action="store_true")
    parser.add_argument("--fixed-num-time-bins", type=int, default=None)
    parser.add_argument("--lat-extended-three-ml", action="store_true")
    parser.add_argument("--plot-joint-lightcurve", dest="plot_joint_lightcurve", action="store_true")
    parser.add_argument("--no-plot-joint-lightcurve", dest="plot_joint_lightcurve", action="store_false")
    parser.set_defaults(plot_joint_lightcurve=None)
    parser.add_argument("--models", nargs="+", default=None, help="拟合模型列表，如 band comp band+bb")
    parser.add_argument("--model-timeout-s", type=float, default=None, help="单模型采样超时上限（秒）")
    parser.add_argument("--effective-area-correction", dest="effective_area_correction", action="store_true", help="启用非参考探测器有效面积交叉定标")
    parser.add_argument("--no-effective-area-correction", dest="effective_area_correction", action="store_false", help="关闭探测器有效面积交叉定标")
    parser.set_defaults(effective_area_correction=None)
    parser.add_argument("--effective-area-prior", choices=("gaussian", "uniform"), default=None, help="有效面积修正因子先验形式")
    parser.add_argument("--effective-area-sigma", type=float, default=None, help="有效面积高斯先验标准差")
    parser.add_argument("--show-config", action="store_true", help="打印生效配置并退出")
    parser.add_argument("--check-env", action="store_true", help="检查核心科学依赖可用性并退出")
    parser.add_argument("--dry-run", action="store_true", help="只解析参数并输出拟分析目标，不执行拟合")
    return parser


def _build_download_parser() -> argparse.ArgumentParser:
    from .gbm_download import add_download_arguments

    parser = argparse.ArgumentParser(description="Download Fermi GBM burst data")
    add_download_arguments(parser)
    return parser


def _build_lat_gcn_parser() -> argparse.ArgumentParser:
    from .lat_gcn_extract import add_extract_arguments

    parser = argparse.ArgumentParser(description="Refresh GCN archive and extract Fermi-LAT data")
    add_extract_arguments(parser)
    return parser


def _build_lat_download_parser() -> argparse.ArgumentParser:
    from .lat_download import add_download_arguments

    parser = argparse.ArgumentParser(description="Download Fermi-LAT Extended data through threeML")
    add_download_arguments(parser)
    return parser


def _build_selection_parser() -> argparse.ArgumentParser:
    from .joint_selection import add_selection_arguments

    parser = argparse.ArgumentParser(description="Select GRBs ready for GBM+LAT joint analysis")
    add_selection_arguments(parser)
    return parser


def _build_slice_pulses_parser() -> argparse.ArgumentParser:
    from .pulse_slicing import add_pulse_slicing_arguments

    parser = argparse.ArgumentParser(description="BTI-safe GRB pulse peak/valley slicing workflow")
    add_pulse_slicing_arguments(parser)
    return parser


def _build_cospatial_parser() -> argparse.ArgumentParser:
    from .cospatial.runner import add_cospatial_arguments

    parser = argparse.ArgumentParser(description="MeV-GeV prompt emission co-spatiality workflows")
    add_cospatial_arguments(parser)
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "download-gbm":
        args = _build_download_parser().parse_args(argv[1:])
        args.command = "download-gbm"
        return args
    if argv and argv[0] == "update-lat-gcn":
        args = _build_lat_gcn_parser().parse_args(argv[1:])
        args.command = "update-lat-gcn"
        return args
    if argv and argv[0] == "download-lat":
        args = _build_lat_download_parser().parse_args(argv[1:])
        args.command = "download-lat"
        return args
    if argv and argv[0] == "select":
        args = _build_selection_parser().parse_args(argv[1:])
        args.command = "select"
        return args
    if argv and argv[0] == "slice-pulses":
        args = _build_slice_pulses_parser().parse_args(argv[1:])
        args.command = "slice-pulses"
        return args
    if argv and argv[0] == "cospatial":
        args = _build_cospatial_parser().parse_args(argv[1:])
        args.command = "cospatial"
        return args

    args = _build_analysis_parser().parse_args(argv)
    args.command = "analyze"
    return args


def cli_main(argv=None):
    args = parse_args(argv)
    if args.command == "download-gbm":
        from .gbm_download import cli_main_from_args

        return cli_main_from_args(args)
    if args.command == "update-lat-gcn":
        from .lat_gcn_extract import cli_main_from_args

        return cli_main_from_args(args)
    if args.command == "download-lat":
        from .lat_download import cli_main_from_args

        return cli_main_from_args(args)
    if args.command == "select":
        from .joint_selection import cli_main_from_args

        return cli_main_from_args(args)
    if args.command == "slice-pulses":
        from .pulse_slicing import cli_main_from_args

        return cli_main_from_args(args)
    if args.command == "cospatial":
        from .cospatial.runner import cli_main_from_args

        return cli_main_from_args(args)

    if getattr(args, "check_env", False):
        import importlib
        mods = ("numpy", "scipy", "astropy", "pandas", "matplotlib", "yaml", "threeML", "astromodels", "dynesty")
        for m in mods:
            try:
                importlib.import_module(m)
                print(f"[OK] {m}")
            except Exception as exc:
                print(f"[MISSING] {m}: {exc}")
        return 0
    overrides = GRBRunOverrides(lat_three_ml_full=True if args.lat_extended_three_ml else None,
                                plot_joint_lightcurve=args.plot_joint_lightcurve,
                                models=tuple(args.models) if getattr(args, "models", None) else None,
                                model_fit_timeout_s=getattr(args, "model_timeout_s", None),
                                effective_area_correction=getattr(args, "effective_area_correction", None),
                                effective_area_prior=getattr(args, "effective_area_prior", None),
                                effective_area_sigma=getattr(args, "effective_area_sigma", None))
    if args.show_config or args.dry_run:
        from .config import GRBProjectConfig
        from .project import _default_model_list

        cfg = GRBProjectConfig(analysis_mode=args.analysis_mode)
        for key, value in vars(overrides).items():
            if value is not None:
                setattr(cfg, key, value)
        cfg.models = _default_model_list(cfg, overrides)
        cfg.result_root = args.result_root or cfg.result_root
        cfg.summary_csv_name = args.summary_csv_name or cfg.summary_csv_name
        cfg.fixed_num_time_bins = args.fixed_num_time_bins
        if args.show_config:
            print(cfg)
        else:
            print({"grbs": args.grbs, "analysis_mode": cfg.analysis_mode, "models": cfg.models,
                  "result_root": cfg.result_root, "model_fit_timeout_s": cfg.model_fit_timeout_s,
                  "effective_area_correction": cfg.effective_area_correction, "effective_area_prior": cfg.effective_area_prior,
                  "effective_area_sigma": cfg.effective_area_sigma})
        return 0

    if overrides.is_empty():
        overrides = None
    return main(target_grbs=args.grbs, analysis_mode=args.analysis_mode, result_root=args.result_root,
                summary_csv_name=args.summary_csv_name, session_log=args.session_log,
                fixed_num_time_bins=args.fixed_num_time_bins, run_overrides=overrides)
