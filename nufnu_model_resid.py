# -*- coding: utf-8 -*-
"""nF(nuFnu) 纯模型面板 + 前向折叠残差面板（对齐论文 Figure 3/5 发表级样式）。

- 上方面板：最佳拟合模型在 E^2 dN/dE 表示下的总曲线与各物理成分（不画数据点），
  图例置于右上角内部：总谱深灰实线、Band 蓝色虚线、BB 深红点线。
- 下方面板：前向折叠残差 Residual (sigma)，逐探测器彩色标记 + ±1 误差棒，
  ±3 sigma 灰色虚线 + 0 sigma 黑色实线，图例置于右上角内部，横轴 Energy (keV)。
- 输出文件名保持不变：
    bs_{bnname}_{model_str}_{suffix}_nufnu_model_resid_{bin_start}-{bin_end}.pdf / .png
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import NullLocator

from .separate_spectr import ENERGY_TO_ERG
from .publication_style import save_publication_figure


# ==================== 模型名称与图例映射 ====================
MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "band": "Band",
    "Band": "Band",
    "band+bb": "Band+BB",
    "Band+BB": "Band+BB",
    "comp": "COMP",
    "COMP": "COMP",
    "cpl": "CPL",
    "comp+bb": "COMP+BB",
    "COMP+BB": "COMP+BB",
    "cpl+bb": "CPL+BB",
    "band+pl": "Band+PL",
    "Band+PL": "Band+PL",
    "band+bb+pl": "Band+BB+PL",
    "Band+BB+PL": "Band+BB+PL",
    "2sbpl": "2SBPL",
    "mbb": "mBB",
    "band+mbb": "Band+mBB",
}

TOP_LABELS: Dict[str, str] = {
    "Band": "Band component",
    "band": "Band component",
    "BB": "BB component",
    "Blackbody": "BB component",
    "bb": "BB component",
    "Cutoff_powerlaw": "COMP component",
    "COMP": "COMP component",
    "CPL": "CPL component",
    "PL": "PL component",
    "Powerlaw": "PL component",
    "powerlaw": "PL component",
}

RESID_LABELS: Dict[str, str] = {
    "n3": "NaI n3",
    "n6": "NaI n6",
    "n7": "NaI n7",
    "b0": "BGO b0",
    "b1": "BGO b1",
    "LAT": "LAT",
}

_NAI_PALETTE = [
    ("o", "#4e79a7"),
    ("s", "#f28e2b"),
    ("P", "#9467bd"),
    ("*", "#17becf"),
    ("X", "#8c564b"),
]
# ============================================================


def _format_model_title(model_str: str) -> str:
    if not model_str:
        return "Model"
    return MODEL_DISPLAY_NAMES.get(model_str, MODEL_DISPLAY_NAMES.get(model_str.lower(), model_str))


def _model_components(spectral_model):
    funcs = getattr(spectral_model, "_functions", None)
    if funcs:
        return [(str(getattr(f, "name", None) or type(f).__name__), f) for f in funcs]
    name = getattr(spectral_model, "name", None) or type(spectral_model).__name__
    return [(str(name), spectral_model)]


def read_folded_residuals(folded_json: str) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """从 folded_counts_plot.json 读出逐探测器残差：[(det, x, y, yerr)]。"""
    if not folded_json or not os.path.exists(folded_json):
        return []
    with open(folded_json, "r", encoding="utf-8") as fh:
        fc = json.load(fh)
    axes = fc.get("axes", [])
    if len(axes) < 2:
        return []
    ax0, ax1 = axes[0], axes[1]

    dets = []
    for ln in ax0.get("lines", []):
        lb = str(ln.get("label") or "")
        if lb.endswith("Model"):
            dets.append(lb[: -len("Model")].strip())

    data_lines = []
    for ln in ax1.get("lines", []):
        x, y = ln.get("x"), ln.get("y")
        if x is None or y is None or len(x) <= 2:
            continue
        data_lines.append((np.asarray(x, float), np.asarray(y, float)))

    coll_yerr = []
    for c in ax1.get("collections", []):
        seg = c.get("segments")
        if seg is None:
            continue
        xs, half = [], []
        for e in seg:
            arr = np.asarray(e, dtype=float)
            if arr.shape != (2, 2):
                xs.append(np.nan)
                half.append(np.nan)
                continue
            xs.append(arr[0, 0])
            half.append(abs(arr[1, 1] - arr[0, 1]) / 2.0)
        if xs:
            coll_yerr.append((np.asarray(xs, float), np.asarray(half, float)))

    out = []
    for i, (x, y) in enumerate(data_lines):
        det = dets[i] if i < len(dets) else "det%d" % i
        yerr = np.ones_like(y)
        best = None
        best_d = None
        for cx, ch in coll_yerr:
            d = abs(len(cx) - len(x))
            if best_d is None or d < best_d:
                best_d, best = d, (cx, ch)
        if best is not None and len(best[0]) == len(x):
            yerr = best[1]
        out.append((det, x, y, yerr))
    return out


def _resolve_det_styles(series) -> Dict[str, Tuple[str, str, str]]:
    """为各探测器分配样式：(marker, color, legend_label)。

    n3 固定蓝色圆点、n7 固定橙色方块；若没有 n7（如 n6+n3），第二个 NaI 自动取橙色方块以保持高对比度。
    """
    styles: Dict[str, Tuple[str, str, str]] = {}
    nai_dets = [det for det, *_ in series if det.lower().startswith("n")]
    # 去重保序
    seen_nai = []
    for d in nai_dets:
        if d not in seen_nai:
            seen_nai.append(d)

    used_idx = set()
    if "n3" in seen_nai:
        styles["n3"] = (_NAI_PALETTE[0][0], _NAI_PALETTE[0][1], RESID_LABELS.get("n3", "NaI n3"))
        used_idx.add(0)
    if "n7" in seen_nai:
        styles["n7"] = (_NAI_PALETTE[1][0], _NAI_PALETTE[1][1], RESID_LABELS.get("n7", "NaI n7"))
        used_idx.add(1)

    next_i = 0
    for d in seen_nai:
        if d in styles:
            continue
        while next_i in used_idx and next_i < len(_NAI_PALETTE) - 1:
            next_i += 1
        mk, col = _NAI_PALETTE[next_i % len(_NAI_PALETTE)]
        used_idx.add(next_i)
        styles[d] = (mk, col, RESID_LABELS.get(d, f"NaI {d}"))

    for det, *_ in series:
        if det in styles:
            continue
        low = det.lower()
        if low == "lat":
            styles[det] = ("D", "#d95f5f", RESID_LABELS.get(det, "LAT"))
        elif low == "b0":
            styles[det] = ("^", "#59a14f", RESID_LABELS.get(det, "BGO b0"))
        elif low == "b1":
            styles[det] = ("v", "#2e8b57", RESID_LABELS.get(det, "BGO b1"))
        elif low.startswith("b"):
            styles[det] = ("^", "#59a14f", RESID_LABELS.get(det, f"BGO {det}"))
        else:
            styles[det] = ("o", "#7f7f7f", RESID_LABELS.get(det, det))
    return styles


def _component_style(label: str, index: int) -> Tuple[str, str, float]:
    """返回 (linestyle, color, linewidth)。index 0 为总谱。"""
    lower = str(label).lower()
    if index == 0:
        return "-", "#333333", 1.8
    if "bb" in lower or "blackbody" in lower:
        return ":", "#b22222", 1.5
    if "band" in lower or "comp" in lower or "cutoff" in lower or "cpl" in lower or "2sbpl" in lower:
        return "--", "#1f77b4", 1.35
    if "pl" in lower or "powerlaw" in lower:
        return "-.", "#2ca02c", 1.3
    ls, col = [(":", "#b22222"), ("--", "#1f77b4"), ("-.", "#2ca02c")][(index - 1) % 3]
    return ls, col, 1.35


def _top_curve_label(raw_label: str, index: int, model_str: str) -> str:
    mtitle = _format_model_title(model_str or raw_label)
    if index == 0:
        if raw_label in ("total", "Band+BB (total)", "Band (total)") and model_str:
            return f"{mtitle} (total)"
        if model_str:
            return f"{mtitle} (total)"
        return raw_label if "(total)" in raw_label else f"{mtitle} (total)"
    return TOP_LABELS.get(raw_label, raw_label)


def _original_upper_limit(total: np.ndarray) -> Tuple[float, float]:
    valid = total[np.isfinite(total) & (total > 0)]
    if not valid.size:
        return 1e-10, 1e-3
    peak = float(np.max(valid))
    y_bot = 1e-10 if peak > 5e-9 else peak * 1e-5
    y_top = peak * 60.0
    return y_bot, y_top


def _apply_top_yticks(ax_top) -> None:
    lo, hi = ax_top.get_ylim()
    if lo <= 0 or hi <= lo:
        return
    lg_bot, lg_top = np.log10(lo), np.log10(hi)
    span = lg_top - lg_bot
    step = max(1, int(np.ceil(span / 6.0)))
    ticks = []
    value = np.floor(lg_top)
    while value >= np.ceil(lg_bot) - 1e-9 and len(ticks) < 10:
        ticks.append(10.0 ** value)
        value -= step
    if len(ticks) >= 2:
        ax_top.set_yticks(sorted(ticks))


def _plot_residuals(ax, series) -> None:
    det_styles = _resolve_det_styles(series)
    drawn = 0
    seen_labels = set()
    for det, x, y, yerr in series:
        marker, color, label = det_styles.get(det, ("o", "#7f7f7f", det))
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr)
        if not np.any(mask):
            continue
        show_label = label if label not in seen_labels else "_nolegend_"
        if show_label != "_nolegend_":
            seen_labels.add(label)
            drawn += 1
        ax.errorbar(
            x[mask], y[mask], yerr=np.abs(yerr[mask]),
            fmt=marker, ms=2.6, color=color, ecolor=color,
            elinewidth=0.58, capsize=0, linestyle="none",
            label=show_label, alpha=0.78, zorder=3,
        )

    ax.axhline(0.0, color="#222222", linewidth=0.85, zorder=1)
    for yy in (-3.0, 3.0):
        ax.axhline(yy, color="#999999", linewidth=0.65, linestyle="--", zorder=1)
    ax.set_ylim(-5.0, 5.0)
    ax.set_yticks([-5, 0, 5])
    ax.set_ylabel(r"Residual ($\sigma$)", fontsize=11)
    if drawn:
        ncol = 2 if drawn >= 3 else drawn
        ax.legend(fontsize=8.2, ncol=ncol, frameon=False,
                  loc="upper right", handletextpad=0.3, columnspacing=0.9)


def build_nufnu_figure(
    energy,
    labels,
    curves,
    series,
    has_lat: bool,
    emax: float,
    *,
    model_str: str = "",
    bnname: str = "",
    bin_start: Optional[float] = None,
    bin_end: Optional[float] = None,
    title: Optional[str] = None,
):
    """按审稿发表级样式构建“E^2 dN/dE 模型 + 残差”双联图。"""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(6.5, 6.0), sharex=True,
        gridspec_kw=dict(height_ratios=[2.6, 1.0], hspace=0.055),
    )

    # ---- 上面板：纯模型 nF 曲线 ----
    for index, (label, y) in enumerate(zip(labels, curves)):
        disp = _top_curve_label(label, index, model_str)
        linestyle, color, linewidth = _component_style(label, index)
        array = np.asarray(y, dtype=float)
        mask = np.isfinite(energy) & np.isfinite(array) & (array > 0)
        if not np.any(mask):
            continue
        ax_top.loglog(
            np.asarray(energy)[mask], array[mask],
            linestyle=linestyle, linewidth=linewidth, color=color,
            label=disp, zorder=5 - index,
        )

    ax_top.set_xlim(5.0, emax * 1.8)
    y_bot, y_top = _original_upper_limit(np.asarray(curves[0], dtype=float))
    ax_top.set_ylim(y_bot, y_top)
    _apply_top_yticks(ax_top)
    ax_top.set_ylabel(r"$E^{2}\,dN/dE$  (erg cm$^{-2}$ s$^{-1}$)", fontsize=11)
    ax_top.legend(fontsize=9, frameon=False, loc="upper right")

    if title is None and bnname:
        mode = "GBM+LAT" if has_lat else "GBM only"
        mtitle = _format_model_title(model_str) if model_str else (labels[0] if labels else "Model")
        if bin_start is not None and bin_end is not None:
            title = f"{bnname}  {float(bin_start):.2f}--{float(bin_end):.2f} s ({mode}; {mtitle})"
        else:
            title = f"{bnname} ({mode}; {mtitle})"
    if title:
        ax_top.set_title(title, fontsize=10.5, pad=6)

    # ---- 下面板：前向折叠残差 ----
    _plot_residuals(ax_bot, series)
    ax_bot.set_xlabel("Energy (keV)", fontsize=11)

    for axis in (ax_top, ax_bot):
        axis.tick_params(axis="both", which="both", direction="in", top=True, right=True, labelsize=10)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(0.9)
    ax_top.tick_params(labelbottom=False)

    return fig, ax_top, ax_bot


def _read_meta_energy_max(reproducibility_dir: Optional[str]) -> Optional[float]:
    if not reproducibility_dir:
        return None
    path = os.path.join(reproducibility_dir, "fit_parameters.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        value = float(meta.get("energy_max_keV"))
        if value > 0:
            return value
    except Exception:  # noqa: BLE001
        return None
    return None


def plot_model_nufnu_with_residuals(
    bs,
    spectral_model,
    plugins,
    lat_plugin,
    model_str: str,
    bnname: str,
    result_dir: str,
    bin_start: float,
    bin_end: float,
    analysis_mode: str = "gbm+lat",
    detector_names: Optional[List[str]] = None,
    reproducibility_dir: Optional[str] = None,
    plot_style: Optional[dict] = None,
) -> Optional[str]:
    """生成“nF 纯模型 + 前向折叠残差”图；返回输出路径，失败返回 None。"""
    def log(msg: str) -> None:
        try:
            from .logging_utils import log as _log
            _log(msg)
        except Exception:  # noqa: BLE001
            print(msg)

    try:
        has_lat = ("lat" in str(analysis_mode).lower()) and (lat_plugin is not None)
        emax = _read_meta_energy_max(reproducibility_dir) or (1.0e8 if has_lat else 4.0e4)
        xs = np.logspace(np.log10(8.0), np.log10(emax), 300)
        k0 = ENERGY_TO_ERG
        y_total = k0 * xs * xs * np.asarray(spectral_model(xs), dtype=float)

        labels = [f"{_format_model_title(model_str)} (total)"]
        curves = [y_total]
        components = _model_components(spectral_model)
        if len(components) > 1:
            for label, func in components:
                try:
                    yc = k0 * xs * xs * np.asarray(func(xs), dtype=float)
                    labels.append(TOP_LABELS.get(label, label))
                    curves.append(yc)
                except Exception as exc:  # noqa: BLE001
                    log("警告: 绘制成分 %s 失败: %s" % (label, exc))

        series = []
        if reproducibility_dir:
            fp = os.path.join(reproducibility_dir, "folded_counts_plot.json")
            series = read_folded_residuals(fp)
        if not series:
            series = _residuals_from_plugins(plugins, lat_plugin, detector_names)

        fig, ax_top, ax_bot = build_nufnu_figure(
            xs, labels, curves, series, has_lat, emax,
            model_str=model_str, bnname=bnname, bin_start=bin_start, bin_end=bin_end,
        )

        suffix = "gbm_lat" if has_lat else "gbm"
        base = "bs_%s_%s_%s_nufnu_model_resid_%s-%s" % (
            bnname, model_str, suffix, bin_start, bin_end)
        pdf_path = os.path.join(result_dir, base + ".pdf")
        save_publication_figure(fig, pdf_path)
        try:
            fig.savefig(os.path.join(result_dir, base + ".png"), dpi=240, bbox_inches="tight")
        except Exception:  # noqa: BLE001
            pass
        plt.close(fig)
        log("已保存 nF 模型+残差图: %s" % pdf_path)
        return pdf_path
    except Exception as exc:  # noqa: BLE001
        log("警告: 生成 nF 模型+残差图失败: %s" % exc)
        try:
            plt.close("all")
        except Exception:  # noqa: BLE001
            pass
        return None


def _residuals_from_plugins(plugins, lat_plugin, detector_names):
    entries = []
    for i, plugin in enumerate(plugins or []):
        label = str(detector_names[i]) if detector_names and i < len(detector_names) else "det%d" % i
        entries.append((label, plugin))
    if lat_plugin is not None:
        entries.append(("LAT", lat_plugin))
    out = []
    for label, plugin in entries:
        try:
            mid = np.asarray(plugin._observed_spectrum.mid_points, dtype=float)
            obs = np.asarray(plugin.source_rate, dtype=float)
            mod = np.asarray(plugin.expected_model_rate, dtype=float)
            err = np.asarray(plugin.source_rate_error, dtype=float)
        except Exception:  # noqa: BLE001
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            res = (obs - mod) / err
        good = (err > 0) & ~((obs == 0.0) & (mod == 0.0))
        out.append((label, mid[good], res[good], np.ones(int(good.sum()))))
    return out