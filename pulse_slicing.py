#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRB 脉冲峰谷自动剪切工作流 (独立轻量版，无需启动 threeML/CALDB)
1. 读取 GBM TTE + run_metadata.json (自动定位最佳 NaI 探头)
2. 自动加载 bti_registry.yaml / --exclude-intervals，预先避开官方 BTI（堆积/饱和/丢包）窗口
3. 多项式拟合背景 + 8-900 keV 净计数率脉冲峰谷识别 + 最小净计数/SNR 合并（在每个干净子窗内独立切分）
   - 可选 --single-pulse-split: 对高信噪比单脉冲按峰值切分为上升/衰减段
4. 输出诊断图 (*_pulse_cuts.png，含灰色斜线 BTI 遮罩)、统计表 (pulse_segments_summary.csv) 与 grb_project 兼容 YAML
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

if __package__:
    from .config import default_data_dir, default_result_root
else:  # python pulse_slicing.py
    from config import default_data_dir, default_result_root

DEFAULT_DATA_DIR = Path(default_data_dir())
DEFAULT_RESULTS_ROOT = Path(default_result_root())
DEFAULT_BTI_REGISTRY = Path(__file__).resolve().parent / "bti_registry.yaml"


def parse_intervals(spec: str) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "--" in part:
            a, b = part.split("--", 1)
            t0, t1 = float(a), -float(b)
        else:
            idx = part.find("-", 1)
            if idx <= 0:
                continue
            t0, t1 = float(part[:idx]), float(part[idx + 1 :])
        if t1 > t0:
            out.append((t0, t1))
    return out


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    cleaned = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    if not cleaned:
        return []
    merged: List[Tuple[float, float]] = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-9:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def subtract_intervals(
    t_start: float,
    t_stop: float,
    excludes: Sequence[Tuple[float, float]],
    min_dt: float = 0.08,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Subtract merged BTI intervals from [t_start, t_stop], returning (clean_windows, clipped_bti)."""
    clipped = merge_intervals(
        (max(t_start, a), min(t_stop, b))
        for a, b in excludes
        if min(t_stop, b) > max(t_start, a)
    )
    if not clipped:
        return [(float(t_start), float(t_stop))], []
    windows: List[Tuple[float, float]] = []
    cur = float(t_start)
    for b0, b1 in clipped:
        if b0 - cur >= min_dt:
            windows.append((float(cur), float(b0)))
        cur = max(cur, b1)
    if t_stop - cur >= min_dt:
        windows.append((float(cur), float(t_stop)))
    return windows, clipped


def load_bti_intervals(
    bnname: str,
    registry_path: Optional[Path] = DEFAULT_BTI_REGISTRY,
    extra_spec: str = "",
    use_lat: bool = False,
) -> Tuple[List[Tuple[float, float]], str]:
    intervals: List[Tuple[float, float]] = []
    notes: List[str] = []
    if registry_path and Path(registry_path).exists():
        data = yaml.safe_load(Path(registry_path).read_text(encoding="utf-8")) or {}
        for item in data.get("bti_bursts", []) if isinstance(data, dict) else []:
            if not isinstance(item, dict):
                continue
            if item.get("bnname") == bnname or item.get("name") == bnname:
                for pair in item.get("gbm_bti") or []:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        intervals.append((float(pair[0]), float(pair[1])))
                if use_lat:
                    for pair in item.get("lat_bti") or []:
                        if isinstance(pair, (list, tuple)) and len(pair) == 2:
                            intervals.append((float(pair[0]), float(pair[1])))
                if item.get("source"):
                    notes.append(str(item["source"]))
                break
    if extra_spec:
        intervals.extend(parse_intervals(extra_spec))
        notes.append("CLI --exclude-intervals")
    return merge_intervals(intervals), "; ".join(notes)


def _find_burst_result_dirs(bnname: str, results_root: Optional[Path]) -> List[Path]:
    if not results_root or not Path(results_root).exists():
        return []
    root = Path(results_root)
    candidates: List[Path] = []
    direct = root / bnname
    if direct.exists():
        candidates.append(direct)
    for mp in sorted(list(root.glob("*/run_metadata.json")) + list(root.glob("*/*/run_metadata.json"))):
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if str(meta.get("bnname") or "").strip().lower() == bnname.lower() and mp.parent not in candidates:
                candidates.append(mp.parent)
        except Exception:
            continue
    return candidates


def load_burst_metadata(
    bnname: str,
    results_root: Optional[Path],
    meta_file: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> Dict:
    if meta_file is not None:
        mp = Path(meta_file)
        if not mp.exists():
            raise FileNotFoundError(f"未找到指定的 metadata 文件: {mp}")
        return json.loads(mp.read_text(encoding="utf-8"))

    for rdir in _find_burst_result_dirs(bnname, results_root):
        mp = rdir / "run_metadata.json"
        if mp.exists():
            return json.loads(mp.read_text(encoding="utf-8"))

    # Fallback: read special_bursts.yaml or bcat FITS if run_metadata.json does not exist yet
    out: Dict[str, object] = {"bnname": bnname}
    try:
        from .special_bursts import load_special_burst_config

        scfg = load_special_burst_config(None, bnname, None) or {}
        if scfg.get("active_interval"):
            out["active_interval"] = scfg["active_interval"]
        if scfg.get("background_interval"):
            out["background_interval"] = scfg["background_interval"]
    except Exception:
        pass
    if ("active_interval" not in out) and data_dir is not None:
        bcats = sorted((Path(data_dir) / bnname).glob("glg_bcat_all_*.fit*"))
        if bcats:
            try:
                hdr = fits.getheader(bcats[-1], 0)
                t90_s = hdr.get("T90_START")
                t90_d = hdr.get("T90")
                if t90_s is not None and t90_d is not None and float(t90_d) > 0:
                    out["active_interval"] = f"{float(t90_s):g}-{float(t90_s) + float(t90_d):g}"
            except Exception:
                pass
    return out


def pick_nai_detectors(bnname: str, data_dir: Path, results_root: Optional[Path]) -> List[str]:
    grb_dir = data_dir / bnname
    for rdir in _find_burst_result_dirs(bnname, results_root):
        for mf in sorted(rdir.glob("*/reproducibility/*/manifest.json")):
            try:
                d = json.loads(mf.read_text(encoding="utf-8"))
                dets = [str(x) for x in d.get("detectors", []) if str(x).lower().startswith("n")]
                if dets:
                    return dets[:2]
            except Exception:
                pass
    try:
        from .gbm_detector_selection import select_gbm_detectors

        dets, *_ = select_gbm_detectors(str(grb_dir))
    except (ImportError, OSError, KeyError, IndexError):
        # 独立脚本缺少包上下文、姿态或响应文件时按计数回退，不绕过已知的入射角限制。
        pass
    else:
        nais = [d for d in dets if str(d).lower().startswith("n")]
        if not nais:
            raise ValueError(f"{bnname}: 无入射角小于 60° 的 NaI 探测器")
        return nais[:2]
    counts = []
    for p in sorted(grb_dir.glob("glg_tte_n*_*.fit*")):
        det = p.name.split("_")[2]
        try:
            with fits.open(p) as hdul:
                counts.append((len(hdul["EVENTS"].data), det))
        except Exception:
            continue
    counts.sort(reverse=True)
    if not counts:
        raise FileNotFoundError(f"{grb_dir} 未找到 NaI TTE 文件")
    return [d for _, d in counts[:2]]


def resolve_tte_file(grb_dir: Path, det: str) -> Path:
    matches = sorted(glob.glob(str(grb_dir / f"glg_tte_{det}_{grb_dir.name}_v*.fit*")))
    if not matches:
        matches = sorted(glob.glob(str(grb_dir / f"glg_tte_{det}_*.fit*")))
    if not matches:
        raise FileNotFoundError(f"缺少 {det} TTE: {grb_dir}")
    return Path(matches[-1])


def kev_band_to_echan(tte_path: Path, emin_kev: float, emax_kev: float) -> Tuple[int, int]:
    with fits.open(tte_path) as hdul:
        eb = hdul["EBOUNDS"].data
        e_mid = 0.5 * (eb["E_MIN"] + eb["E_MAX"])
        idx = np.where((e_mid >= emin_kev) & (e_mid <= emax_kev))[0]
        if len(idx) == 0:
            return 0, len(e_mid) - 1
        return int(idx[0]), int(idx[-1])


def load_summed_nai_events(
    bnname: str, data_dir: Path, results_root: Path
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """返回 (dets, t_8_900, t_8_50, t_50_300) 合并光子到达时间。"""
    grb_dir = data_dir / bnname
    dets = pick_nai_detectors(bnname, data_dir, results_root)
    t_full, t_low, t_high = [], [], []
    for det in dets:
        p = resolve_tte_file(grb_dir, det)
        c0_full, c1_full = kev_band_to_echan(p, 8.0, 900.0)
        c0_lo, c1_lo = kev_band_to_echan(p, 8.0, 50.0)
        c0_hi, c1_hi = kev_band_to_echan(p, 50.0, 300.0)
        with fits.open(p) as hdul:
            trig = float(hdul["PRIMARY"].header.get("TRIGTIME", hdul["EVENTS"].header.get("TRIGTIME", 0.0)))
            ev = hdul["EVENTS"].data
            times = ev["TIME"].astype(np.float64) - trig
            pha = ev["PHA"].astype(np.int32)
        t_full.append(times[(pha >= c0_full) & (pha <= c1_full)])
        t_low.append(times[(pha >= c0_lo) & (pha <= c1_lo)])
        t_high.append(times[(pha >= c0_hi) & (pha <= c1_hi)])
    return (
        dets,
        np.sort(np.concatenate(t_full)),
        np.sort(np.concatenate(t_low)),
        np.sort(np.concatenate(t_high)),
    )


def fit_polynomial_background(
    events: np.ndarray, bkg_intervals: Sequence[Tuple[float, float]], dt_bkg: float = 1.0, deg: int = 2
) -> np.poly1d:
    xs, ys = [], []
    for a, b in bkg_intervals:
        ev_seg = events[(events >= a) & (events < b)]
        n_b = max(4, int(np.ceil((b - a) / max(1e-3, dt_bkg))))
        edges = np.linspace(float(a), float(b), n_b + 1)
        cnts, _ = np.histogram(ev_seg, bins=edges)
        widths = np.diff(edges)
        xs.append(0.5 * (edges[:-1] + edges[1:]))
        ys.append(cnts / widths)
    if not xs:
        return np.poly1d([0.0])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    use_deg = min(deg, max(0, len(x) // 4))
    coeffs = np.polyfit(x, y, use_deg)
    return np.poly1d(coeffs)


def segment_stats(
    events: np.ndarray, poly_bkg: np.poly1d, a: float, b: float
) -> Tuple[int, float, float, float]:
    n_src = int(np.sum((events >= a) & (events < b)))
    grid = np.linspace(a, b, 32)
    bkg_rate = np.maximum(0.0, poly_bkg(grid))
    n_bkg = float(np.trapezoid(bkg_rate, grid) if hasattr(np, "trapezoid") else np.trapz(bkg_rate, grid))
    n_net = float(n_src - n_bkg)
    snr = n_net / np.sqrt(max(1.0, n_src + 0.25 * n_bkg))
    return n_src, n_bkg, n_net, snr


def detect_peak_valley_cuts(
    events: np.ndarray,
    poly_bkg: np.poly1d,
    t_start: float,
    t_stop: float,
    dt: Optional[float] = None,
    smooth_sigma_bins: float = 1.6,
    min_peak_prominence_sigma: float = 4.5,
    min_peak_frac: float = 0.05,
    min_peak_dist_s: Optional[float] = None,
    min_net_counts: float = 1200.0,
    min_snr: float = 10.0,
    min_seg_dt: float = 0.30,
    single_pulse_split: bool = False,
    suppress_left_edge_peaks: bool = False,
    suppress_right_edge_peaks: bool = False,
) -> Dict:
    """平滑净计数率识别脉冲峰 -> 峰间极小值定位波谷 -> 贪心合并低信噪比残段（严格封闭子窗事件与精确端点）。"""
    t0_f, t1_f = float(t_start), float(t_stop)
    dur = t1_f - t0_f
    if dur <= 0:
        raise ValueError(f"Invalid window [{t0_f}, {t1_f}]")
    # Strict pre-filtering: only photons strictly within [t0_f, t1_f) may affect histogram, peak finding, or counts
    win_events = events[(events >= t0_f) & (events < t1_f)]

    if dt is None:
        dt = float(np.clip(round(dur / 140.0 / 0.064) * 0.064, 0.064, 0.512))
    if min_peak_dist_s is None:
        min_peak_dist_s = max(3.0 * dt, min(1.8, 0.04 * dur))

    # Exact grid ending precisely at t1_f (zero bin overshoot across BTI boundary)
    n_bins = max(6, int(np.ceil(dur / dt)))
    edges = np.linspace(t0_f, t1_f, n_bins + 1)
    dt_eff = float(edges[1] - edges[0])

    cnts, _ = np.histogram(win_events, bins=edges)
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bkg_rate = np.maximum(0.0, poly_bkg(centers))
    raw_net_rate = cnts / widths - bkg_rate
    smooth_net = gaussian_filter1d(raw_net_rate, sigma=smooth_sigma_bins, mode="nearest")

    med_bkg_rate = float(np.median(bkg_rate)) if len(bkg_rate) else 10.0
    sigma_rate = np.sqrt(max(1.0, med_bkg_rate * dt_eff)) / dt_eff
    max_smooth = float(np.max(smooth_net)) if len(smooth_net) else 0.0
    prom_thresh = max(min_peak_prominence_sigma * sigma_rate, min_peak_frac * max(1.0, max_smooth))
    dist_bins = max(2, int(round(min_peak_dist_s / dt_eff)))

    peak_idx, _ = find_peaks(smooth_net, prominence=prom_thresh, distance=dist_bins)
    if len(peak_idx) > 0 and (suppress_left_edge_peaks or suppress_right_edge_peaks):
        keep = []
        n_c = len(smooth_net)
        for idx_p in peak_idx:
            if suppress_left_edge_peaks and idx_p <= 1:
                continue
            if suppress_right_edge_peaks and idx_p >= n_c - 2:
                continue
            keep.append(int(idx_p))
        peak_idx = np.array(keep, dtype=int)
    if len(peak_idx) == 0 and len(win_events) > 0 and max_smooth > 0.0:
        cand_pk = int(np.argmax(smooth_net))
        is_cut_wall = (suppress_left_edge_peaks and cand_pk <= 1) or (
            suppress_right_edge_peaks and cand_pk >= len(smooth_net) - 2
        )
        if not is_cut_wall:
            peak_idx = np.array([cand_pk], dtype=int)

    # Keep FULL floating-point boundary precision during calculations & configuration output
    valleys: List[float] = []
    for k in range(len(peak_idx) - 1):
        i0, i1 = int(peak_idx[k]), int(peak_idx[k + 1])
        if i1 - i0 < 2:
            continue
        vmin = i0 + int(np.argmin(smooth_net[i0 : i1 + 1]))
        valleys.append(float(centers[vmin]))

    if single_pulse_split and len(valleys) == 0 and len(peak_idx) >= 1 and dur >= 2.0 * min_seg_dt:
        tpk = float(centers[int(peak_idx[0])])
        if t0_f + min_seg_dt < tpk < t1_f - min_seg_dt:
            valleys = [tpk]

    raw_bounds = (
        [t0_f]
        + sorted(set(v for v in valleys if t0_f + min_seg_dt < v < t1_f - min_seg_dt))
        + [t1_f]
    )

    segs: List[List[float]] = [[raw_bounds[i], raw_bounds[i + 1]] for i in range(len(raw_bounds) - 1)]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (a, b) in enumerate(segs):
            _, _, n_net, snr = segment_stats(win_events, poly_bkg, a, b)
            if (b - a) < min_seg_dt or n_net < min_net_counts or snr < min_snr:
                if i == 0:
                    segs[1][0] = a
                elif i == len(segs) - 1:
                    segs[-2][1] = b
                else:
                    _, _, net_l, _ = segment_stats(win_events, poly_bkg, *segs[i - 1])
                    _, _, net_r, _ = segment_stats(win_events, poly_bkg, *segs[i + 1])
                    if net_l <= net_r:
                        segs[i - 1][1] = b
                    else:
                        segs[i + 1][0] = a
                segs.pop(i)
                changed = True
                break

    named_segs = []
    for idx, (a, b) in enumerate(segs, 1):
        n_src, n_bkg, n_net, snr = segment_stats(win_events, poly_bkg, a, b)
        named_segs.append(
            {
                "name": f"seg{idx}",
                "start": float(a),
                "stop": float(b),
                "dt_s": float(b - a),
                "src_counts": n_src,
                "bkg_counts": round(n_bkg, 1),
                "net_counts": round(n_net, 1),
                "snr": round(snr, 2),
            }
        )
    if named_segs:
        best_i = max(range(len(named_segs)), key=lambda i: named_segs[i]["net_counts"])
        named_segs[best_i]["name"] = f"seg{best_i + 1}_main"

    return {
        "dt": dt_eff,
        "centers": centers,
        "raw_net_rate": raw_net_rate,
        "smooth_net": smooth_net,
        "peak_times": centers[peak_idx] if len(peak_idx) else np.array([], dtype=float),
        "peak_rates": smooth_net[peak_idx] if len(peak_idx) else np.array([], dtype=float),
        "segments": named_segs,
    }


def detect_cuts_excluding_bti(
    events: np.ndarray,
    poly_bkg: np.poly1d,
    t_start: float,
    t_stop: float,
    bti_intervals: Sequence[Tuple[float, float]],
    dt: Optional[float] = None,
    smooth_sigma_bins: float = 1.6,
    min_peak_prominence_sigma: float = 4.5,
    min_peak_frac: float = 0.05,
    min_net_counts: float = 1200.0,
    min_snr: float = 10.0,
    min_seg_dt: float = 0.30,
    single_pulse_split: bool = False,
) -> Dict:
    """在剔除 BTI 后的各连续干净子窗内独立执行脉冲峰谷切分，并合并光变曲线用于绘图。"""
    dur_full = max(0.1, t_stop - t_start)
    dt_use = dt if dt is not None else float(np.clip(round(dur_full / 140.0 / 0.064) * 0.064, 0.064, 0.512))
    clean_windows, clipped_bti = subtract_intervals(t_start, t_stop, bti_intervals, min_dt=min(0.10, min_seg_dt))
    if not clean_windows:
        raise ValueError(f"剔除 BTI {clipped_bti} 后 [{t_start}, {t_stop}] 无剩余可用时间窗")

    n_full = max(6, int(np.ceil(dur_full / dt_use)))
    edges_full = np.linspace(float(t_start), float(t_stop), n_full + 1)
    dt_use = float(edges_full[1] - edges_full[0])
    cnts_full, _ = np.histogram(events[(events >= t_start) & (events < t_stop)], bins=edges_full)
    centers_full = 0.5 * (edges_full[:-1] + edges_full[1:])
    raw_full = cnts_full / np.diff(edges_full) - np.maximum(0.0, poly_bkg(centers_full))

    all_segs: List[Dict] = []
    smooth_curves: List[Tuple[np.ndarray, np.ndarray]] = []
    peak_t_list: List[np.ndarray] = []
    peak_r_list: List[np.ndarray] = []

    for w0, w1 in clean_windows:
        touch_left_bti = any(abs(w0 - b1) <= 1e-6 for _, b1 in clipped_bti)
        touch_right_bti = any(abs(w1 - b0) <= 1e-6 for b0, _ in clipped_bti)
        res_w = detect_peak_valley_cuts(
            events,
            poly_bkg,
            w0,
            w1,
            dt=min(dt_use, max(0.032, (w1 - w0) / 8.0)) if (w1 - w0) < 6.0 * dt_use else dt_use,
            smooth_sigma_bins=smooth_sigma_bins,
            min_peak_prominence_sigma=min_peak_prominence_sigma,
            min_peak_frac=min_peak_frac,
            min_peak_dist_s=max(3.0 * dt_use, min(1.8, 0.04 * dur_full)),
            min_net_counts=min_net_counts,
            min_snr=min_snr,
            min_seg_dt=min_seg_dt,
            single_pulse_split=single_pulse_split,
            suppress_left_edge_peaks=touch_left_bti,
            suppress_right_edge_peaks=touch_right_bti,
        )
        smooth_curves.append((res_w["centers"], res_w["smooth_net"]))
        peak_t_list.append(res_w["peak_times"])
        peak_r_list.append(res_w["peak_rates"])
        all_segs.extend(res_w["segments"])

    for idx, seg in enumerate(all_segs, 1):
        seg["name"] = f"seg{idx}"
    if all_segs:
        best_i = max(range(len(all_segs)), key=lambda i: all_segs[i]["net_counts"])
        all_segs[best_i]["name"] = f"seg{best_i + 1}_main"

    # Hard verification post-check: no final segment may intersect ANY clipped BTI interval
    for seg in all_segs:
        for b0, b1 in clipped_bti:
            if min(seg["stop"], b1) > max(seg["start"], b0) + 1e-12:
                raise AssertionError(f"BTI leakage detected: segment {seg} overlaps BTI [{b0}, {b1}]")

    return {
        "dt": dt_use,
        "centers": centers_full,
        "raw_net_rate": raw_full,
        "smooth_curves": smooth_curves,
        "peak_times": np.concatenate(peak_t_list) if peak_t_list else np.array([]),
        "peak_rates": np.concatenate(peak_r_list) if peak_r_list else np.array([]),
        "segments": all_segs,
        "clean_windows": clean_windows,
        "bti_clipped": clipped_bti,
    }


def upsert_yaml(
    yaml_path: Path,
    bnname: str,
    active_interval: str,
    background_interval: str,
    segments: List[Dict],
    exclude_intervals: Optional[Sequence[Tuple[float, float]]] = None,
) -> None:
    if yaml_path.exists():
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    else:
        data = {}
    bursts = data.get("special_bursts", [])
    if not isinstance(bursts, list):
        bursts = []
    entry = {
        "name": bnname,
        "bnname": bnname,
        "description": f"{bnname} 自动脉冲峰谷切分 ({len(segments)} 段" + (", 已避开 BTI)" if exclude_intervals else ")"),
        "active_interval": active_interval,
        "background_interval": background_interval,
        "time_segments": [{"name": s["name"], "start": s["start"], "stop": s["stop"]} for s in segments],
    }
    if exclude_intervals:
        entry["exclude_intervals"] = [f"{a:g}-{b:g}" for a, b in exclude_intervals]
    replaced = False
    for idx, item in enumerate(bursts):
        if isinstance(item, dict) and item.get("bnname") == bnname:
            bursts[idx] = entry
            replaced = True
            break
    if not replaced:
        bursts.append(entry)
    data["special_bursts"] = bursts
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def plot_pulse_cuts(
    bnname: str,
    nai_dets: List[str],
    t_low: np.ndarray,
    t_high: np.ndarray,
    poly_low: np.poly1d,
    poly_high: np.poly1d,
    res: Dict,
    t_start: float,
    t_stop: float,
    out_png: Path,
) -> None:
    dt = res["dt"]
    edges = np.arange(t_start, t_stop + 0.5 * dt, dt)
    if len(edges) < 6:
        edges = np.linspace(t_start, t_stop, 7)
    centers = 0.5 * (edges[:-1] + edges[1:])
    c_low, _ = np.histogram(t_low, bins=edges)
    c_high, _ = np.histogram(t_high, bins=edges)
    r_low = c_low / np.diff(edges) - np.maximum(0.0, poly_low(centers))
    r_high = c_high / np.diff(edges) - np.maximum(0.0, poly_high(centers))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.8), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.0]}, dpi=180)
    shades = ["#e0f2fe", "#fef3c7", "#dcfce7", "#fce7f3", "#ede9fe", "#ffedd5"]

    ax1.step(centers, res["raw_net_rate"], where="mid", color="#64748b", lw=0.8, alpha=0.65, label=f"NaI ({','.join(nai_dets)}) 8-900 keV net rate (dt={dt:.3f}s)")
    for c_idx, (cx, cy) in enumerate(res["smooth_curves"]):
        ax1.plot(cx, cy, color="#0f172a", lw=1.6, label="Smoothed net rate (clean)" if c_idx == 0 else None)
    if len(res["peak_times"]):
        ax1.scatter(res["peak_times"], res["peak_rates"], marker="v", s=55, color="#dc2626", zorder=5, label=f"Peaks (N={len(res['peak_times'])})")

    ymax = max(1.0, float(np.max(res["raw_net_rate"])) * 1.28)
    ymin = min(-0.08 * ymax, float(np.min(res["raw_net_rate"])) * 1.1)

    for b_idx, (b0, b1) in enumerate(res.get("bti_clipped", [])):
        lbl = "Official GBM BTI (excluded)" if b_idx == 0 else None
        ax1.axvspan(b0, b1, facecolor="#cbd5e1", edgecolor="#475569", hatch="///", alpha=0.55, zorder=1, label=lbl)
        ax2.axvspan(b0, b1, facecolor="#cbd5e1", edgecolor="#475569", hatch="///", alpha=0.55, zorder=1)
        ax1.text(
            0.5 * (b0 + b1), ymax * 0.55,
            f"BTI excluded\n{b0:.2f}-{b1:.2f}s",
            ha="center", va="center", fontsize=7.6, color="#334155", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#475569", alpha=0.92),
            zorder=6,
        )

    for idx, seg in enumerate(res["segments"]):
        c = shades[idx % len(shades)]
        ax1.axvspan(seg["start"], seg["stop"], color=c, alpha=0.55, zorder=0)
        ax2.axvspan(seg["start"], seg["stop"], color=c, alpha=0.55, zorder=0)
        if idx > 0:
            ax1.axvline(seg["start"], color="#dc2626", ls="--", lw=1.2, alpha=0.85)
            ax2.axvline(seg["start"], color="#dc2626", ls="--", lw=1.2, alpha=0.85)
        xm = 0.5 * (seg["start"] + seg["stop"])
        y_lbl = ymax * (0.95 if idx % 2 == 0 else 0.78)
        ax1.text(
            xm, y_lbl,
            f"{seg['name']}\n{seg['start']:.2f}-{seg['stop']:.2f}s\nSNR={seg['snr']:.0f}",
            ha="center", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94a3b8", alpha=0.90),
        )

    ax1.axhline(0, color="#94a3b8", ls=":", lw=0.9)
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Net Count Rate (cnt/s)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.0, frameon=True)

    ax2.step(centers, r_low, where="mid", color="#2563eb", lw=1.0, alpha=0.85, label="8-50 keV net rate")
    ax2.step(centers, r_high, where="mid", color="#ea580c", lw=1.0, alpha=0.85, label="50-300 keV net rate")
    ax2.axhline(0, color="#94a3b8", ls=":", lw=0.9)
    ax2.set_xlim(t_start, t_stop)
    ax2.set_xlabel("Time since Trigger (s)")
    ax2.set_ylabel("Net Rate (cnt/s)")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    bti_note = f", BTI excluded: {len(res.get('bti_clipped', []))}" if res.get("bti_clipped") else ""
    fig.suptitle(f"{bnname} Pulse Peak-Valley Segmentation ({len(res['segments'])} segments{bti_note})", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def process_burst(bnname: str, args) -> List[Dict]:
    meta = load_burst_metadata(
        bnname,
        getattr(args, "results_root", None),
        meta_file=getattr(args, "meta_file", None),
        data_dir=getattr(args, "data_dir", None),
    )
    active_str = str(meta.get("active_interval") or "").strip()
    bkg_str = str(getattr(args, "background_interval", None) or meta.get("background_interval") or "").strip()
    act = parse_intervals(active_str)
    if getattr(args, "t_start", None) is not None and getattr(args, "t_stop", None) is not None:
        t_start, t_stop = float(args.t_start), float(args.t_stop)
    else:
        if not act:
            raise ValueError(f"{bnname}: 无有效 active_interval: {active_str}（请传 --t-start/--t-stop 或 --meta-file）")
        t_start, t_stop = act[0]
        if getattr(args, "t_start", None) is not None:
            t_start = float(args.t_start)
        if getattr(args, "t_stop", None) is not None:
            t_stop = float(args.t_stop)
    bkg_intervals = parse_intervals(bkg_str)
    if not bkg_intervals:
        bkg_intervals = [(t_start - 30.0, t_start - 10.0), (t_stop + 15.0, t_stop + 45.0)]
        bkg_str = f"{t_start - 30.0:g}--{abs(t_start - 10.0):g},{t_stop + 15.0:g}-{t_stop + 45.0:g}" if (t_start - 10.0) < 0 else ""

    if args.no_bti:
        bti_intervals, bti_note = [], ""
    else:
        bti_intervals, bti_note = load_bti_intervals(bnname, args.bti_registry, args.exclude_intervals)
    if bti_intervals:
        print(f"[BTI] {bnname}: excluding {bti_intervals} ({bti_note})")

    nai_dets, t_full, t_low, t_high = load_summed_nai_events(bnname, args.data_dir, args.results_root)
    dt_bkg = args.dt if args.dt is not None else max(0.256, round((t_stop - t_start) / 140.0, 3))
    poly_full = fit_polynomial_background(t_full, bkg_intervals, dt_bkg)
    poly_low = fit_polynomial_background(t_low, bkg_intervals, dt_bkg)
    poly_high = fit_polynomial_background(t_high, bkg_intervals, dt_bkg)

    res = detect_cuts_excluding_bti(
        t_full, poly_full, t_start, t_stop,
        bti_intervals=bti_intervals,
        dt=args.dt, smooth_sigma_bins=args.smooth_sigma,
        min_peak_prominence_sigma=args.prom_sigma, min_peak_frac=args.min_peak_frac,
        min_net_counts=args.min_net_counts, min_snr=args.min_snr, min_seg_dt=args.min_seg_dt,
        single_pulse_split=args.single_pulse_split,
    )

    out_png = args.out_dir / f"{bnname}_pulse_cuts.png"
    plot_pulse_cuts(bnname, nai_dets, t_low, t_high, poly_low, poly_high, res, t_start, t_stop, out_png)
    upsert_yaml(args.yaml_out, bnname, f"{t_start:g}-{t_stop:g}", bkg_str, res["segments"], res.get("bti_clipped"))
    return [
        {
            "bnname": bnname,
            "nai_dets": ",".join(nai_dets),
            "bti_excluded": ";".join(f"{a:g}-{b:g}" for a, b in res.get("bti_clipped", [])),
            **s,
            "png": str(out_png),
        }
        for s in res["segments"]
    ]


def add_pulse_slicing_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("bursts", nargs="+", help="GRB 编号列表，如 bn180720598 bn230812790")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--meta-file", type=Path, default=None, help="显式指定 run_metadata.json 路径")
    ap.add_argument("--background-interval", type=str, default=None, help="覆盖本底区间字符串")
    ap.add_argument("--out-dir", type=Path, default=Path.cwd() / "pulse_cuts_out")
    ap.add_argument("--yaml-out", type=Path, default=None)
    ap.add_argument("--bti-registry", type=Path, default=DEFAULT_BTI_REGISTRY)
    ap.add_argument("--exclude-intervals", type=str, default="", help="额外强制排除的时间窗，如 0.50-1.70,5.0-6.0")
    ap.add_argument("--no-bti", action="store_true", help="禁用官方 BTI 自动排除")
    ap.add_argument("--t-start", type=float, default=None, help="覆盖起点时间(s)")
    ap.add_argument("--t-stop", type=float, default=None, help="覆盖终点时间(s)")
    ap.add_argument("--dt", type=float, default=None, help="光变曲线分箱步长(s)，默认自适应")
    ap.add_argument("--smooth-sigma", type=float, default=1.6, help="高斯平滑核宽度(bins)")
    ap.add_argument("--prom-sigma", type=float, default=4.5, help="脉冲峰最小显著性突起(sigma)")
    ap.add_argument("--min-peak-frac", type=float, default=0.05, help="脉冲峰相对全局最大速率最小占比")
    ap.add_argument("--min-net-counts", type=float, default=1200.0, help="单段最小净计数")
    ap.add_argument("--min-snr", type=float, default=10.0, help="单段最小 SNR")
    ap.add_argument("--min-seg-dt", type=float, default=0.30, help="单段最小时长(s)")
    ap.add_argument("--single-pulse-split", action="store_true", help="对无波谷的单个高信噪比脉冲按峰值拆分为上升/衰减两段")
    return ap


def cli_main_from_args(args: argparse.Namespace) -> int:
    if getattr(args, "yaml_out", None) is None:
        args.yaml_out = Path(args.out_dir) / "special_pulse_segments.yaml"
    all_rows: List[Dict] = []
    for bn in args.bursts:
        rows = process_burst(bn, args)
        all_rows.extend(rows)
        print(f"[OK] {bn}: {len(rows)} segments -> {args.out_dir / (bn + '_pulse_cuts.png')}")
        for r in rows:
            print(f"   {r['name']:10s} [{r['start']:6.2f}, {r['stop']:6.2f}] dt={r['dt_s']:5.2f}s net={r['net_counts']:8.1f} SNR={r['snr']:6.1f}")

    if all_rows:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        csv_out = args.out_dir / "pulse_segments_summary.csv"
        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"Summary CSV: {csv_out}")
        print(f"YAML config: {args.yaml_out}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="GRB 脉冲峰谷自动剪切脚本 (含官方 BTI 自动排除)")
    add_pulse_slicing_arguments(ap)
    args = ap.parse_args(argv)
    return cli_main_from_args(args)


if __name__ == "__main__":
    main()
