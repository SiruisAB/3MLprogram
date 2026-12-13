# -*- coding: utf-8 -*-
"""单模型贝叶斯光谱拟合与 summary 条目构建。"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.io import fits as pyfits

from .logging_utils import log
from .publication_style import (
    save_publication_figure,
    style_corner_figure,
    style_diagnostic_figure,
)
from .reproducibility_export import (
    export_counts_figure_data,
    export_spectral_reproducibility_bundle,
)

logg = logging.getLogger("threeML")


def _rate_for_target_plot_bins(plugin, target_bins: int = 5) -> float:
    try:
        expected_rate = np.asarray(plugin.expected_model_rate, dtype=float)
        total_rate = float(np.nansum(expected_rate))
    except Exception:  # noqa: BLE001
        return -1.0
    if not np.isfinite(total_rate) or total_rate <= 0:
        return -1.0
    return float(np.nextafter(total_rate / max(1, int(target_bins)), 0.0))


def _counts_plot_min_rates(
    analysis,
    lat_plugin,
    bnname: str,
    lat_target_bins: int = 5,
) -> list[float]:
    gbm_min_rate = 1.0
    if bnname == "bn231222310":
        gbm_min_rate = 0.01 if lat_plugin is not None else 2.0
    rates: list[float] = []
    for plugin in analysis.data_list.values():
        if lat_plugin is not None and plugin is lat_plugin:
            rates.append(_rate_for_target_plot_bins(plugin, lat_target_bins))
        else:
            rates.append(gbm_min_rate)
    return rates


def _collect_boundary_warnings(model, param_dict: Dict[str, object], tol_frac: float = 0.01) -> list[str]:
    """检测自由参数中位值是否贴近先验或硬边界（默认 <1% 跨度）。"""
    warnings_out: list[str] = []
    free_params = getattr(model, "free_parameters", {}) or {}
    for pname, pobj in free_params.items():
        prior = getattr(pobj, "prior", None)
        lo = getattr(prior, "lower_bound", None)
        hi = getattr(prior, "upper_bound", None)
        if lo is None:
            lo = getattr(pobj, "min_value", None)
        if hi is None:
            hi = getattr(pobj, "max_value", None)
        lo = getattr(lo, "value", lo)
        hi = getattr(hi, "value", hi)
        if lo is None or hi is None:
            continue
        try:
            lo_f = float(lo)
            hi_f = float(hi)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(lo_f) and np.isfinite(hi_f) and hi_f > lo_f):
            continue
        clean_name = str(pname).replace(":", "_").replace("+", "_").replace(" ", "_")
        val_raw = param_dict.get(f"{clean_name}_value", getattr(pobj, "value", None))
        val_raw = getattr(val_raw, "value", val_raw)
        try:
            val = float(val_raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val):
            continue
        prior_name = type(prior).__name__.lower() if prior is not None else ""
        use_log = ("log" in prior_name) and lo_f > 0 and hi_f > 0
        if use_log:
            val_pos = max(val, lo_f)
            span = np.log10(hi_f) - np.log10(lo_f)
            if span <= 0:
                continue
            d_lo = (np.log10(val_pos) - np.log10(lo_f)) / span
            d_hi = (np.log10(hi_f) - np.log10(min(val_pos, hi_f))) / span
        else:
            span = hi_f - lo_f
            d_lo = (val - lo_f) / span
            d_hi = (hi_f - val) / span
        short_name = str(pname).split("GRB.spectrum.main.")[-1]
        if d_lo < tol_frac:
            warnings_out.append(f"{short_name}={val:.4g}@{lo_f:.4g}(low)")
        elif d_hi < tol_frac:
            warnings_out.append(f"{short_name}={val:.4g}@{hi_f:.4g}(high)")
    return warnings_out


def _run_bayesian_analysis_for_model(
    model_str: str,
    grb_name: str,
    bnname: str,
    ra: float,
    dec: float,
    datalist,
    plugins,
    lat_plugin,
    dets: List[str],
    result_dir: str, #result_dir / model_str这里使用的是这样的
    bin_start: float,
    bin_end: float,
    duration: float,
    analysis_mode: str,
    requested_analysis_mode: Optional[str] = None,
    plot_style: Optional[dict] = None,
    sampling_done_callback=None,
) -> Dict:
    from grb_project.modelbuild import Blackbody, build_model
    from .separate_spectr import discrete_spectr
    from threeML import BayesianAnalysis, Model, PointSource, display_spectrum_model_counts, plot_spectra

    fluxdata_dir = os.path.join(result_dir, "fluxdata")
    os.makedirs(fluxdata_dir, exist_ok=True)

    spectral_model = build_model(model_str, analysis_mode=analysis_mode)
    grb = PointSource("GRB", ra=ra, dec=dec, spectral_shape=spectral_model)
    model = Model(grb)
    model.display(complete=True)

    bs = BayesianAnalysis(model, datalist)
    # GRB_SAMPLER=emcee 时走 MCMC 后端(独立验证用, 不产 lnZ); 默认 dynesty_nested。
    _sampler_name = os.environ.get("GRB_SAMPLER", "dynesty_nested")
    bs.set_sampler(_sampler_name)
    # review 专用：允许用环境变量覆盖采样器参数（默认与正式流程一致：700 / 0.1）
    _n_live_points = int(os.environ.get("GRB_NLIVE_POINTS", "700"))
    _dlogz = float(os.environ.get("GRB_DLOGZ", "0.1"))
    # dynesty>=3.0 (threeML>=2.5) API: setup() 只收 nlive/bound;
    # dlogz/sample 等运行参数经 BayesianAnalysis.sample() 透传给 run_nested()。
    # threeML 2.6.1 包装层: setup(**kwargs) 会透传给 dynesty.NestedSampler 构造器,
    # 构造器收 sample= -> sampling=, bound= -> bounding=; dlogz 属于 run_nested()。
    #
    # GRB_DYNESTY_NCPU 采样级并行已于 2026-10-18 烟测否决并回滚:
    # 3ML 闭包经 dill 序列化到 spawn worker 后, GBM/LAT 插件的 response 缓存
    # 失效, 似然错乱(lnZ 差 2 个量级); 无序列化时强引用闭包本身正常。
    # 故 >1 仅告警忽略, 保持单进程采样。模型级并行(model_workers=2)不受影响。
    if _sampler_name == "multinest":
        # MultiNest 交叉验证: 与 dynesty 同为嵌套采样但独立实现(含 INS/常模效率
        # 选项), 用于双峰后验的第三方复核。ev=0.5 对标 dynesty dlogz=0.1 的严格度。
        _mn_dir = os.environ.get("GRB_MN_CHAIN_DIR", "mn_chains")
        # MultiNest C 库对链文件后缀有硬截断(post_equal_weights.dat 被写成
        # post_equal_we), pymultinest 分析器按全名找 → 全部 bin 失败。
        # 修法: 先跑(链文件按截断名落地), 再把截断名 symlink/复制成全名,
        # 然后让 3ML 后处理在同名目录下找到它。故 chain_name 仍传短前缀。
        _mn_prefix = os.path.join(result_dir, _mn_dir, "mn-")
        os.makedirs(os.path.dirname(_mn_prefix), exist_ok=True)
        bs.sampler.setup(
            n_live_points=int(os.environ.get("GRB_MN_NLIVE", "1400")),
            chain_name=_mn_prefix,
            resume=False, auto_clean=True,
            importance_nested_sampling=False,
            multimodal=True, const_efficiency_mode=False,
            evidence_tolerance=float(os.environ.get("GRB_MN_EVTOL", "0.5")),
            max_modes=int(os.environ.get("GRB_MN_MAXMODES", "8")),
        )
        # C 库截断名 -> 全名: analyzer 在 sample() 内部就会读链文件,
        # 必须在 run 前就位 —— patch Analyzer.__init__ 在构造时做复制。
        import shutil as _sh
        import pymultinest.analyse as _pma

        def _mn_fix_files(basename):
            _pairs = [
                # Analyzer 期望名(C 库截断后实际落盘名)
                ("post_equal_we", "post_equal_weights.dat"),
                ("post_separate", "post_separate.dat"),
                ("stats.dat", "stats.dat"),
                ("summary.txt", "summary.txt"),
                ("ev.dat", "ev.dat"),
                (".txt", ".txt"),
            ]
            for _s, _f in _pairs:
                _src = basename + _s
                _dst = basename + _f
                if _s != _f and os.path.exists(_src) and not os.path.exists(_dst):
                    _sh.copy(_src, _dst)

        _OrigAnalyzer = _pma.Analyzer

        class _FixingAnalyzer(_OrigAnalyzer):
            def __init__(self, n_params, outputfiles_basename=None, **kw):
                _mn_fix_files(str(outputfiles_basename))
                super().__init__(n_params, outputfiles_basename=outputfiles_basename, **kw)

        _pma.Analyzer = _FixingAnalyzer
        try:
            bs.sample(quiet=True)
        finally:
            _pma.Analyzer = _OrigAnalyzer
        bs.restore_median_fit()
        if sampling_done_callback is not None:
            sampling_done_callback()
        _lnz_out = bs.sampler.log_marginal_likelihood
    elif _sampler_name == "emcee":
        _n_iter = int(os.environ.get("GRB_EMCEE_ITER", "20000"))
        _n_walkers = int(os.environ.get("GRB_EMCEE_WALKERS", "64"))
        _n_burn = int(os.environ.get("GRB_EMCEE_BURN", "5000"))
        bs.sampler.setup(n_iterations=_n_iter, n_burn_in=_n_burn,
                         n_walkers=_n_walkers)
        bs.sample(quiet=True)
        if sampling_done_callback is not None:
            sampling_done_callback()
        # emcee 不产 lnZ: 标记 NaN, 汇总流程里 BIC 仍可用
        _lnz_out = float("nan")
    else:
        _ncpu = int(os.environ.get("GRB_DYNESTY_NCPU", "1"))
        if _ncpu > 1:
            logg.warning("GRB_DYNESTY_NCPU=%s 已忽略: 采样级并行经验证会产生错误似然", _ncpu)
        # Keep progress visible for targeted diagnostics; default remains quiet
        # for batch runs.
        _dynesty_quiet = os.environ.get("GRB_DYNESTY_QUIET", "1") == "1"
        # dynesty 3.x changed the wrapper default: threeML 2.6 no longer
        # forwards bootstrap=0, so sample="auto" for ndim < 10 silently uses
        # five bootstrap realizations. That inflates the bounding ellipsoid
        # and made the same GRB240825A band+bb fit spend millions of likelihood
        # calls at ~0.1% efficiency. Restore the old threeML 2.4 behavior by
        # default; allow an explicit override for controlled tests.
        _dynesty_bootstrap = int(os.environ.get("GRB_DYNESTY_BOOTSTRAP", "0"))
        _dynesty_enlarge = float(os.environ.get("GRB_DYNESTY_ENLARGE", "1.0"))
        _dynesty_bound = os.environ.get("GRB_DYNESTY_BOUND", "multi")
        _dynesty_setup = {
            "nlive": _n_live_points,
            "bound": _dynesty_bound,
            "sample": "auto",
            "bootstrap": _dynesty_bootstrap,
        }
        if _dynesty_bootstrap == 0:
            _dynesty_setup["enlarge"] = _dynesty_enlarge
        try:
            bs.sampler.setup(**_dynesty_setup)
            bs.sample(quiet=_dynesty_quiet, dlogz=_dlogz)
        except TypeError:
            # ? API ?? (threeML 2.4.x + dynesty 2.x)
            bs.sampler.setup(
                n_live_points=_n_live_points,
                bound=_dynesty_bound,
                sample="auto",
                dlogz=_dlogz,
                bootstrap=_dynesty_bootstrap,
                enlarge=_dynesty_enlarge if _dynesty_bootstrap == 0 else None,
            )
            bs.sample(quiet=_dynesty_quiet)
        bs.restore_median_fit()
        if sampling_done_callback is not None:
            sampling_done_callback()
        _lnz_out = None

    log_marginal_likelihood = (_lnz_out
                              if _sampler_name == "emcee"
                              else bs.sampler.log_marginal_likelihood)
    suffix = "gbm_lat" if "lat" in analysis_mode.lower() else "gbm"
    # 绘图能量上限按"请求模式"统一：降级为 GBM-only 的 bin 图也画到 1e8 keV；
    # 文件名 suffix 与拟合先验仍按实际拟合（fit_mode）如实走。
    plot_mode = str(requested_analysis_mode or analysis_mode)

    corner_fig = bs.results.corner_plot()
    corner_fig_path = os.path.join(result_dir, f"bs_{bnname}_{model_str}_{bin_start}-{bin_end}_{suffix}_corner_plot.png")
    style_corner_figure(corner_fig, plot_style)
    save_publication_figure(corner_fig, corner_fig_path)
    plt.close(corner_fig)

    bs.results.display()

    result_fits_path = os.path.join(result_dir, f"my_results_{bin_start}-{bin_end}.fits")
    bs.results.write_to(result_fits_path, overwrite=True)
    with pyfits.open(result_fits_path) as results_data:
        parameter_values = results_data[1].data.field(1)
        parameter_value_errors = results_data[1].data.field(4)
        parameters = results_data[1].data.field(0)

    reproducibility_dir: Optional[str] = None
    try:
        reproducibility_dir = str(
            export_spectral_reproducibility_bundle(
                bs,
                result_dir=result_dir,
                grb_name=grb_name,
                bnname=bnname,
                model_name=model_str,
                bin_start=bin_start,
                bin_end=bin_end,
                analysis_mode=analysis_mode,
                detector_names=dets,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logg.error("警告: 保存可复现光谱结果失败: %s", exc)

    try:
        lat_target_bins = int((plot_style or {}).get("lat_plot_bins", 5))
        min_rate = _counts_plot_min_rates(
            bs, lat_plugin, bnname, lat_target_bins=lat_target_bins
        )
        logg.info("Counts plot min_rate by dataset: %s", min_rate)
        spec_fig = display_spectrum_model_counts(bs, min_rate=min_rate)
        spec_fig_path = os.path.join(result_dir, f"bs_{bnname}_{model_str}_counts_{suffix}_spectrum_{bin_start}-{bin_end}.png")
        style_diagnostic_figure(spec_fig, plot_style)
        save_publication_figure(spec_fig, spec_fig_path)
        if reproducibility_dir is not None:
            export_counts_figure_data(spec_fig, reproducibility_dir)
        plt.close(spec_fig)
    except Exception as exc:  # noqa: BLE001
        logg.error("警告: 绘制频谱图失败: %s", exc)

    try:
        sed_ene_max = 100 * u.GeV if "lat" in plot_mode.lower() else 100 * u.MeV
        fig_sed = plot_spectra(
            bs.results,
            ene_min=1 * u.keV,
            ene_max=sed_ene_max,
            flux_unit="erg/(cm2 s )",
            use_components=True,
        )
        ax = fig_sed.get_axes()[0]
        ax.set_ylim(1e-10, 1e-5)
        sed_path = os.path.join(result_dir, f"bs_{bnname}_{model_str}_{suffix}_spectrum_{bin_start}-{bin_end}_total.png")
        style_diagnostic_figure(fig_sed, plot_style)
        save_publication_figure(fig_sed, sed_path)
        plt.close(fig_sed)
    except Exception as exc:  # noqa: BLE001
        log(f"警告: 绘制SED图失败: {exc}")

    # 审稿意见（Figure 3）：新增一张“nF 纯模型 + 前向折叠残差”图。
    # 只新增，不改动/覆盖上面既有的既有谱图与文件。
    try:
        from .nufnu_model_resid import plot_model_nufnu_with_residuals
        plot_model_nufnu_with_residuals(
            bs=bs,
            spectral_model=spectral_model,
            plugins=plugins,
            lat_plugin=lat_plugin,
            model_str=model_str,
            bnname=bnname,
            result_dir=result_dir,
            bin_start=bin_start,
            bin_end=bin_end,
            analysis_mode=analysis_mode,
            detector_names=dets,
            reproducibility_dir=reproducibility_dir,
            plot_style=plot_style,
        )
    except Exception as exc:  # noqa: BLE001
        logg.error("警告: 绘制 nF 模型+残差图失败: %s", exc)

    has_spec_prefix = any(str(nm).startswith("GRB.spectrum.") for nm in parameters)
    spectral_parameter_values = (
        [val for nm, val in zip(parameters, parameter_values) if str(nm).startswith("GRB.spectrum.")]
        if has_spec_prefix
        else parameter_values
    )
    try:
        discrete_spectr(
            fluence_plugins=plugins,
            lat=lat_plugin,
            model_str=model_str,
            parameter_values=spectral_parameter_values,
            bs=bs,
            result_dir=result_dir,
            bnname=bnname,
            gbm_detectors=dets,
            bin_start=bin_start,
            bin_end=bin_end,
            analysis_mode=plot_mode,
            output_dir=fluxdata_dir,
            plot_style=plot_style,
        )
    except Exception as exc:  # noqa: BLE001
        logg.error("警告: 绘制分离谱失败: %s", exc)

    stat_frame = bs.results.get_statistic_measure_frame()
    stat_measures = stat_frame["statistical measures"]
    aic = stat_measures["AIC"]
    bic = stat_measures["BIC"]
    raw_dic = stat_measures.get("DIC", float("nan")) if hasattr(stat_measures, "get") else float("nan")
    try:
        dic = float(raw_dic)
    except (TypeError, ValueError):
        dic = float("nan")
    dic_anomaly = bool(
        (not np.isfinite(dic))
        or (np.isfinite(aic) and (abs(dic - float(aic)) > 1000.0 or dic < -5.0 * max(1.0, abs(float(aic)))))
    )
    if dic_anomaly:
        log(f"警告: {bnname} {model_str} [{bin_start:g}-{bin_end:g}] DIC 异常: DIC={dic}, AIC={aic}")

    # 两个能段各有用途，不要混用：
    #  * 基准能段 8 keV - 4e4 keV（GBM 标称能段）对所有暴一致，用于跨暴比较。
    #    原先 Flux 用的是随模式变化的能段，gbm+lat 的暴把 30 MeV - 100 GeV
    #    的外推也算进去，硬谱暴平白高出近三成（beta=-2.2 时占 27.8%），两类不可比。
    #  * 全拟合能段（gbm+lat 到 1e8 keV）是模型实际覆盖的范围，FTot 与 FBB 用它，
    #    两者同段，故 FBB/FTot 内部自洽。
    emin = 8 * u.keV
    fiducial_emax = 3.0e4 * u.keV
    emax = 1e8 * u.keV if "lat" in analysis_mode.lower() else fiducial_emax
    flux_fiducial = bs.results.get_flux(ene_min=emin, ene_max=fiducial_emax)
    flux_total = bs.results.get_flux(ene_min=emin, ene_max=emax)

    def _first_flux_value(table):
        """Return the first flux entry regardless of the DataFrame index label.

        threeML 2.4 indexed get_flux() output by integer, while newer versions
        may use the source name.  Positional access keeps the summary stage
        compatible with both APIs.
        """
        values = table["flux"]
        value = values.iloc[0] if hasattr(values, "iloc") else values[0]
        return value

    flux_fiducial_value = _first_flux_value(flux_fiducial)
    flux_total_value = _first_flux_value(flux_total)
    fluence = flux_fiducial_value * (bin_end - bin_start)

    param_dict: Dict[str, float] = {}
    for i, param_name in enumerate(parameters):
        clean_param_name = param_name.replace(":", "_").replace("+", "_").replace(" ", "_")
        param_dict[f"{clean_param_name}_value"] = parameter_values[i]
        param_dict[f"{clean_param_name}_error"] = parameter_value_errors[i]

    def _compute_bb_energy_flux_erg_cm2_s(k: float, kT: float, emin_keV: float, emax_keV: float, n: int = 4096) -> float:
        try:
            bb = Blackbody()
            bb.K = float(k)
            bb.kT = float(kT)
            es = np.logspace(np.log10(emin_keV), np.log10(emax_keV), n)
            dnde = bb(es)
            trapezoid = getattr(np, "trapezoid", None)
            if trapezoid is None:  # NumPy < 2.0
                trapezoid = np.trapz
            return float(trapezoid(es * dnde, es)) * 1.602176634e-9
        except Exception:
            return float("nan")

    def _get_first_value(keys: List[str]) -> Optional[float]:
        for k in keys:
            if k in param_dict and isinstance(param_dict[k], (int, float)):
                return float(param_dict[k])
        return None

    # ---- FBB（2026-11-18 修订，见 p0_v8/FBB_verification.md 与 grb_project/CHANGELOG.md）----
    # 旧实现：在"逐参数边际中位点"（restore_median_fit 后写入 FITS 的 K_2/kT_2）上手工
    # 积分 BB；而 FTot 走 3ML get_flux = 后验样本通量分布的中位数
    # （threeML/io/calculate_flux.py: best_fit = samples.median）。BB/Band 强简并后验里
    # 边际中位点可偏离后验脊线，FBB(该点) 可大于 FTot(样本中位) → fBB>1 伪影
    # （bn171011810 gbm 2.59、bn220228438 1.35 等）。
    # 新定义：FBB = 后验 BB 通量中位数（与 FTot 同法同点集）；同时给出 16/84% 分位。
    # BB 通量对 K 线性：BBflux(K,kT) = K * Phi(kT)，Phi 预计算插值，逐样本求值。
    f_bb = float("nan")
    f_bb_q16 = float("nan")
    f_bb_q84 = float("nan")
    _fbb_pointwise = float("nan")
    emin_keV = float(emin.to_value(u.keV))
    emax_keV = float(emax.to_value(u.keV))

    def _bb_flux_unit_k(kT_keV: float, n: int = 2048) -> float:
        bb = Blackbody()
        bb.K = 1.0
        bb.kT = float(kT_keV)
        es = np.logspace(np.log10(emin_keV), np.log10(emax_keV), n)
        dnde = bb(es)
        trap = getattr(np, "trapezoid", None)
        if trap is None:  # NumPy < 2.0
            trap = np.trapz
        return float(trap(es * dnde, es)) * 1.602176634e-9

    _FBB_PHI_CACHE = globals().setdefault("_FBB_PHI_CACHE", {})
    _phi_key = (emin_keV, emax_keV)
    if _phi_key not in _FBB_PHI_CACHE:
        kt_grid = np.logspace(np.log10(1.0), np.log10(2.0e3), 160)
        phi_grid = np.array([_bb_flux_unit_k(t) for t in kt_grid])
        ok = np.isfinite(phi_grid) & (phi_grid > 0)
        _FBB_PHI_CACHE[_phi_key] = (kt_grid[ok], np.log(phi_grid[ok]))
    _ktg, _lphig = _FBB_PHI_CACHE[_phi_key]

    def _phi_of(kT_vals):
        return np.exp(np.interp(np.log(np.asarray(kT_vals, float)), np.log(_ktg), _lphig))

    def _composite_bb_indices(names):
        k_i = kt_i = None
        for i, nm in enumerate(names):
            nm_clean = str(nm)
            if model_str in {"band+bb", "comp+bb"}:
                if nm_clean.endswith("composite.K_2"):
                    k_i = i
                elif nm_clean.endswith("composite.kT_2"):
                    kt_i = i
            elif model_str == "blackbody":
                if nm_clean.endswith("Blackbody.K"):
                    k_i = i
                elif nm_clean.endswith("Blackbody.kT"):
                    kt_i = i
        return k_i, kt_i

    try:
        with pyfits.open(result_fits_path) as _rd:
            _names = [str(x) for x in _rd[1].data.field(0)]
            # ANALYSIS_RESULTS 表每参数一行：field("SAMPLES") 直接给出
            # len=n_par 的数组，第 i 个元素即第 i 个参数的样本序列。
            _smp = _rd[1].data.field("SAMPLES")
        k_i, kt_i = _composite_bb_indices(_names)
        if k_i is not None and kt_i is not None and _smp.size:
            n_par = len(_names)
            # SAMPLES 布局：3ML 写盘为每参数一行的 object 数组（len=n_par，每行 1-D
            # 样本序列），同时兼容 (n_samples, n_par) 与 (n_par, n_samples) 两种矩阵。
            # 统一规整为 (n_samples, n_par) 的二维浮点矩阵 smat。
            smat = None
            if _smp.ndim == 1 and len(_smp) == n_par:
                _cols = [np.asarray(_smp[i], float).ravel() for i in range(n_par)]
                _min_len = min((c.size for c in _cols), default=0)
                if _min_len > 0:
                    smat = np.column_stack([c[:_min_len] for c in _cols])
            elif _smp.ndim == 2 and _smp.shape[1] == n_par:
                smat = np.asarray(_smp, dtype=float)
            elif _smp.ndim == 2 and _smp.shape[0] == n_par:
                smat = np.asarray(_smp, dtype=float).T
            smat_ok = smat is not None and smat.ndim == 2 and smat.shape[0] > 0 and smat.shape[1] == n_par
            if smat_ok:
                k_s = np.clip(smat[:, k_i], 0.0, None)
                kt_s = smat[:, kt_i]
                ok = np.isfinite(k_s) & np.isfinite(kt_s) & (kt_s > 0)
                fbb_s = k_s[ok] * _phi_of(kt_s[ok])
                fbb_s = fbb_s[np.isfinite(fbb_s)]
                if fbb_s.size:
                    f_bb = float(np.median(fbb_s))
                    f_bb_q16, f_bb_q84 = (float(x) for x in np.percentile(fbb_s, [16, 84]))
                    # 点式 fBB（2026-11-18）：逐样本 BB_i/Total_i 的中位数。
                    # BB_i 与 Total_i 用同一批样本、同一积分网格，点式保证 BB_i<=Total_i，
                    # 杜绝"BB 通量中位 / 3ML 通量中位"口径的 fBB>1（见 p0_v8/FBB_verification.md）。
                    # 为控制耗时，最多抽 _FBB_MAX_SAMPLES 个样本。
                    _fbb_pointwise = float("nan")
                    try:
                        _FBB_MAX_SAMPLES = globals().setdefault("_FBB_MAX_SAMPLES", 3000)
                        valid_idx = np.flatnonzero(ok & np.all(np.isfinite(smat), axis=1))
                        if valid_idx.size > 0:
                            n_sub = min(valid_idx.size, _FBB_MAX_SAMPLES)
                            rng = np.random.default_rng(20261118)
                            sub = rng.choice(valid_idx, size=n_sub, replace=False)
                            _es = np.logspace(np.log10(emin_keV), np.log10(emax_keV), 2048)
                            _trap = getattr(np, "trapezoid", None)
                            if _trap is None:
                                _trap = np.trapz
                            _has_spec = any(str(nm).startswith("GRB.spectrum.") for nm in _names)
                            _spec_pairs = [
                                (j, str(nm).split(".")[-1])
                                for j, nm in enumerate(_names)
                                if (not _has_spec or str(nm).startswith("GRB.spectrum."))
                            ]
                            ratios = []
                            for si in sub:
                                for j, suf in _spec_pairs:
                                    setattr(spectral_model, suf, float(smat[si, j]))
                                bb_i = float(k_s[si] * _phi_of(kt_s[si]))
                                tot = float(_trap(_es * spectral_model(_es), _es)) * 1.602176634e-9
                                if np.isfinite(bb_i) and np.isfinite(tot) and tot > 0:
                                    ratios.append(bb_i / tot)
                            if ratios:
                                _fbb_pointwise = float(np.median(ratios))
                    except Exception as _exc:  # noqa: BLE001
                        logg.error("警告: 逐样本 fBB 计算失败: %s", _exc)
    except Exception as exc:  # noqa: BLE001
        logg.error("警告: 后验 FBB 计算失败，退回记录点估计: %s", exc)

    if not np.isfinite(f_bb):
        # 退路：记录点手工积分（旧口径），仅在样本不可用时使用
        if model_str == "blackbody":
            bb_k = _get_first_value(["GRB.spectrum.main.Blackbody.K_value"])
            bb_kT = _get_first_value(["GRB.spectrum.main.Blackbody.kT_value"])
            if bb_k is not None and bb_kT is not None:
                f_bb = _compute_bb_energy_flux_erg_cm2_s(bb_k, bb_kT, emin_keV, emax_keV)
        elif model_str in {"band+bb", "comp+bb"}:
            bb_k = _get_first_value(["GRB.spectrum.main.composite.K_2_value"])
            bb_kT = _get_first_value(["GRB.spectrum.main.composite.kT_2_value"])
            if bb_k is not None and bb_kT is not None:
                f_bb = _compute_bb_energy_flux_erg_cm2_s(bb_k, bb_kT, emin_keV, emax_keV)

    boundary_warnings = _collect_boundary_warnings(
        getattr(bs.results, "optimized_model", model), param_dict
    )
    if boundary_warnings:
        bw_text = '; '.join(boundary_warnings)
        log(f"边界告警: {bnname} {model_str} [{bin_start:g}-{bin_end:g}] {bw_text}")
    eff_area_factors = ", ".join(
        f"{k[:-6]}={float(param_dict[k]):.4f}"
        for k in sorted(param_dict)
        if k.startswith("cons_") and k.endswith("_value") and isinstance(param_dict[k], (int, float))
    )

    summary_entry: Dict[str, object] = {
        "grb_name": grb_name,
        "bnname": bnname,
        "model": model_str,
        "analysis_mode": analysis_mode,
        "AIC": aic,
        "BIC": bic,
        "DIC": dic,
        "dic_anomaly": dic_anomaly,
        "boundary_warnings": "; ".join(boundary_warnings),
        "effective_area_factors": eff_area_factors,
        # Flux / Fluence 走基准能段（跨暴可比）；FTot 走全拟合能段（与 FBB 同段）。
        "Flux(erg/cm2/s)": flux_fiducial_value.value,
        "FTot(erg/cm2/s)": flux_total_value.value,
        "Fluence(erg/cm2)": fluence.value,
        "FBB(erg/cm2/s)": f_bb,
        "FBB_q16(erg/cm2/s)": f_bb_q16,
        "FBB_q84(erg/cm2/s)": f_bb_q84,
        "fBB": _fbb_pointwise,
        "log_marginal_likelihood": log_marginal_likelihood,
        "duration": duration,
        "num_time_bins": 1,
        "bin_start_time": bin_start,
        "bin_end_time": bin_end,
        "bin_duration": bin_end - bin_start,
        "reproducibility_dir": reproducibility_dir,
    }
    summary_entry.update(param_dict)
    return summary_entry
