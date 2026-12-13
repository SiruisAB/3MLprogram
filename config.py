# -*- coding: utf-8 -*-
"""GBM/LAT 联合分析配置与运行覆盖参数。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence


# 保留已有工作站的目录布局；其他环境默认使用启动目录。
_LEGACY_ROOT = Path.home() / "lee"
if (_LEGACY_ROOT / "gbmtest").is_dir():
    _DATA_ROOT, _WORK_ROOT = _LEGACY_ROOT, _LEGACY_ROOT / "gbmtest"
else:
    _DATA_ROOT = _WORK_ROOT = Path.cwd()


def default_data_dir() -> str:
    return os.environ.get("GRB_DATA_DIR") or str(_WORK_ROOT / "GBM_data")


def default_result_root() -> str:
    return os.environ.get("GRB_RESULT_ROOT") or str(_WORK_ROOT / "results_last")


def default_catalog_xls() -> str:
    legacy = _DATA_ROOT / "data/GBMcatolog.xls"
    return os.environ.get("GRB_CATALOG_XLS") or str(
        legacy if legacy.is_file() else _DATA_ROOT / "data/GBMcatalog.xls"
    )


@dataclass
class GRBProjectConfig:
    data_dir: str = field(default_factory=default_data_dir)
    gbm_download_dir: str = field(default_factory=default_data_dir)
    lat_filtered_csv: str = field(
        default_factory=lambda: os.environ.get("GRB_LAT_FILTERED_CSV")
        or str(_DATA_ROOT / "data/GRB_FermiLAT_filtered.csv")
    )
    gbm_download_year_from: int = 2022
    gcn_archive_url: str = "https://gcn.nasa.gov/circulars/archive.json.tar.gz"
    gcn_archive_tar: str = str(_DATA_ROOT / "data/archive.json.tar.gz")
    gcn_archive_dir: str = str(_DATA_ROOT / "data/archive.json")
    lat_gcn_output_csv: str = str(_DATA_ROOT / "data/GRB_FermiLAT_Time_Extended.csv")
    lat_download_root: str = str(_DATA_ROOT / "data/fermilat/Extended_data_ex")
    catalog_xls: str = field(default_factory=default_catalog_xls)
    merged_xls: str = str(_DATA_ROOT / "newflietest/merged_grb_fit_results.xlsx")
    fermilat_grb_xls: str = str(_DATA_ROOT / "fermilat-grb.xls")
    result_root: str = field(default_factory=default_result_root)
    summary_csv_name: str = "summary_results.csv"
    analysis_mode: str = "gbm+lat"
    fixed_num_time_bins: Optional[int] = None
    bnname: Optional[str] = None
    grbname: Optional[str] = None
    t0: Optional[float] = None
    t1: Optional[float] = None
    trigger_met: Optional[float] = None
    ra: Optional[float] = None
    dec: Optional[float] = None
    lat_three_ml_full: Optional[bool] = None
    plot_joint_lightcurve: Optional[bool] = None
    gbm_start: Optional[float] = None
    gbm_stop: Optional[float] = None
    gbm_display_pad_before_s: Optional[float] = None
    gbm_display_pad_after_s: Optional[float] = None
    lightcurve_include_lat: Optional[bool] = None
    lightcurve_lat_prob_threshold: Optional[float] = None
    lightcurve_nai_bands_kev: Optional[Sequence[tuple[float, float]]] = None
    lightcurve_bgo_band_kev: Optional[tuple[float, float]] = None
    lightcurve_active_interval: Optional[str] = None
    lightcurve_background_intervals: Optional[Sequence[str]] = None
    models: Optional[Sequence[str]] = None
    parallel_models: bool = True
    model_workers: int = 2
    # 单个模型拟合的 wall-clock 上限（秒），<=0 表示不限时。
    model_fit_timeout_s: float = 1200.0
    plot_style: Optional[dict] = None
    special_yaml: Optional[str] = None
    special_burst_name: Optional[str] = None
    exclude_bti: Optional[bool] = None
    bti_registry_yaml: Optional[str] = None
    effective_area_correction: bool = True
    effective_area_bounds: tuple[float, float] = (0.8, 1.2)
    effective_area_prior: str = "gaussian"
    effective_area_sigma: float = 0.05
    model_preset: Optional[str] = None


@dataclass
class GRBRunOverrides:
    grbname: Optional[str] = None
    t0: Optional[float] = None
    t1: Optional[float] = None
    trigger_met: Optional[float] = None
    ra: Optional[float] = None
    dec: Optional[float] = None
    lat_three_ml_full: Optional[bool] = None
    plot_joint_lightcurve: Optional[bool] = None
    gbm_start: Optional[float] = None
    gbm_stop: Optional[float] = None
    gbm_display_pad_before_s: Optional[float] = None
    gbm_display_pad_after_s: Optional[float] = None
    lightcurve_include_lat: Optional[bool] = None
    lightcurve_lat_prob_threshold: Optional[float] = None
    lightcurve_nai_bands_kev: Optional[Sequence[tuple[float, float]]] = None
    lightcurve_bgo_band_kev: Optional[tuple[float, float]] = None
    lightcurve_active_interval: Optional[str] = None
    lightcurve_background_intervals: Optional[Sequence[str]] = None
    models: Optional[Sequence[str]] = None
    parallel_models: Optional[bool] = None
    model_workers: Optional[int] = None
    model_fit_timeout_s: Optional[float] = None
    plot_style: Optional[dict] = None
    special_yaml: Optional[str] = None
    special_burst_name: Optional[str] = None
    exclude_bti: Optional[bool] = None
    bti_registry_yaml: Optional[str] = None
    effective_area_correction: Optional[bool] = None
    effective_area_bounds: Optional[tuple[float, float]] = None
    effective_area_prior: Optional[str] = None
    effective_area_sigma: Optional[float] = None

    def is_empty(self) -> bool:
        return all(
            getattr(self, k) is None
            for k in (
                "grbname",
                "t0",
                "t1",
                "trigger_met",
                "ra",
                "dec",
                "lat_three_ml_full",
                "plot_joint_lightcurve",
                "gbm_start",
                "gbm_stop",
                "gbm_display_pad_before_s",
                "gbm_display_pad_after_s",
                "lightcurve_include_lat",
                "lightcurve_lat_prob_threshold",
                "lightcurve_nai_bands_kev",
                "lightcurve_bgo_band_kev",
                "lightcurve_active_interval",
                "lightcurve_background_intervals",
                "models",
                "parallel_models",
                "model_workers",
                "model_fit_timeout_s",
                "plot_style",
                "special_yaml",
                "special_burst_name",
                "exclude_bti",
                "bti_registry_yaml",
                "effective_area_correction",
                "effective_area_bounds",
                "effective_area_prior",
                "effective_area_sigma",
            )
        )


def run_overrides_from_config(cfg: GRBProjectConfig) -> Optional[GRBRunOverrides]:
    ov = GRBRunOverrides(
        grbname=cfg.grbname,
        t0=cfg.t0,
        t1=cfg.t1,
        trigger_met=cfg.trigger_met,
        ra=cfg.ra,
        dec=cfg.dec,
        lat_three_ml_full=cfg.lat_three_ml_full,
        plot_joint_lightcurve=cfg.plot_joint_lightcurve,
        gbm_start=cfg.gbm_start,
        gbm_stop=cfg.gbm_stop,
        gbm_display_pad_before_s=cfg.gbm_display_pad_before_s,
        gbm_display_pad_after_s=cfg.gbm_display_pad_after_s,
        lightcurve_include_lat=cfg.lightcurve_include_lat,
        lightcurve_lat_prob_threshold=cfg.lightcurve_lat_prob_threshold,
        lightcurve_nai_bands_kev=cfg.lightcurve_nai_bands_kev,
        lightcurve_bgo_band_kev=cfg.lightcurve_bgo_band_kev,
        lightcurve_active_interval=cfg.lightcurve_active_interval,
        lightcurve_background_intervals=cfg.lightcurve_background_intervals,
        models=cfg.models,
        parallel_models=cfg.parallel_models,
        model_workers=cfg.model_workers,
        model_fit_timeout_s=cfg.model_fit_timeout_s,
        plot_style=cfg.plot_style,
        special_yaml=cfg.special_yaml,
        special_burst_name=cfg.special_burst_name,
        exclude_bti=cfg.exclude_bti,
        bti_registry_yaml=cfg.bti_registry_yaml,
        effective_area_correction=cfg.effective_area_correction,
        effective_area_bounds=cfg.effective_area_bounds,
        effective_area_prior=cfg.effective_area_prior,
        effective_area_sigma=cfg.effective_area_sigma,
    )
    return None if ov.is_empty() else ov
