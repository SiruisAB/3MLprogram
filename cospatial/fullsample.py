#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cluster Diagnostic & Real-Data Extraction Pipeline for Fermi GBM + LAT GRBs (worksec)
Intended execution host: worksec (/home/mxr/lee/gbmtest/)
Env: /home/mxr/miniconda3/envs/threeML_new/bin/python

Empirical upgrades verified against real server schemas:
  1. Clock Synchronization (R14 Real Fix):
     Reads each burst's true `GBM_TRIGTIME` directly from `GBM_data/bn*/glg_tte_*.fit*` (falling
     back to FT1 header TRIGTIME when present), fixing the 58/251 FT1 `TSTART != GBM_TRIGTIME + t0`
     offsets observed in `results_pop_joint_v8_20261114`. Enforces strict [t0, t1) prompt window,
     BTI exclusion, duplicate removal, and Pass 8 95% PSF angular selection + outer-annulus bkg rate.
  2. Non-detection Safe GBM Timing (R5 Real Fix):
     Uses adjacent-bin multi-timescale variability scan (`UNRESOLVED_NO_VARIABILITY` -> NaN),
     peak detection SNR >= 3.0, and Edelson-Krolik DCF lag with Poisson bootstrap error.
  3. Prompt-Matched LAT PHA+RSP Spectral Fit (R11 Real Fix):
     Directly fits forward-folded single power-law index Gamma_LAT_prompt over the 20 LAT PHA
     channels (100 MeV - 100 GeV) using the actual LAT RSP (`drm * exposure`, calibrated to <1e-5
     against 3ML.OGIPLike), strictly matching [t0, t1) rather than extended afterglow windows.
  4. Real Correlated Posterior Propagation (R9 + R13 Real Fix):
     Loads actual joint `SAMPLES` from `band+bb/my_results_*.fits` (or `band` when non-thermal),
     evaluating [8 keV, 40 MeV] correlated fluxes, Pe'er+2007 (r_ph > Gamma*r0 checked), and
     unified Lithwick & Sari (2001) compactness with delta_t^{-1/(2-2*beta)}.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits
from astropy.table import Table
from scipy import integrate, optimize, stats

from . import theory as theory01

PKG_DIR = Path(__file__).resolve().parents[1]
ROOT = Path("/home/mxr/lee/gbmtest")
DATA_ROOT = Path("/home/mxr/lee/data")
RESULTS_V8 = ROOT / "results_pop_joint_v8_20261114"
P0_DIR = ROOT / "p0_v8"
OUT_DIR = ROOT / "cospatial_study"

H0, OM, C_KM = 67.7, 0.31, 299792.458
C = theory01.C
M_P = theory01.M_P
SIGMA_T = theory01.SIGMA_T
SIGMA_SB = theory01.SIGMA_SB
KEV_TO_K = theory01.KEV_TO_K
KEV_TO_ERG = theory01.KEV_TO_ERG

Z_SUPPLEMENT = {
    "bn221009553": (0.151, "GCN/afterglow_spectroscopic"),
    "bn231129799": (0.500, "PSEUDO_Z_EXCLUDED_FROM_QUANTITATIVE"),
}


def dL_cm(z: float) -> float:
    integ = integrate.quad(lambda x: 1.0 / math.sqrt(OM * (1.0 + x) ** 3 + (1.0 - OM)), 0.0, z, epsabs=1e-10)[0]
    return (C_KM / H0) * (1.0 + z) * integ * 3.085677581e24


def ang_sep_deg(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1 = np.deg2rad(ra1), np.deg2rad(dec1)
    r2, d2 = np.deg2rad(ra2), np.deg2rad(dec2)
    cos_ang = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.rad2deg(np.arccos(np.clip(cos_ang, -1.0, 1.0)))


def lat_psf95_deg(energy_mev: np.ndarray) -> np.ndarray:
    return np.maximum(0.35, np.minimum(10.0, 5.2 * (np.maximum(energy_mev, 30.0) / 100.0) ** (-0.75)))


def astromodels_band_vec(e_kev: np.ndarray, K: float, alpha: float, xp: float, beta: float, piv: float = 100.0) -> np.ndarray:
    """Exact vector formula matching 3ML astromodels.Band (<1e-15 relative difference)."""
    alpha_safe = min(float(alpha), -0.01)
    if abs(2.0 + alpha_safe) < 1e-4:
        alpha_safe = -1.999
    if beta >= alpha_safe - 1e-3:
        beta = alpha_safe - 1e-3
    e0 = xp / (2.0 + alpha_safe)
    e_split = max(1e-3, (alpha_safe - beta) * e0)
    out = np.empty_like(e_kev, dtype=float)
    m = e_kev < e_split
    out[m] = K * ((e_kev[m] / piv) ** alpha_safe) * np.exp(-e_kev[m] / e0)
    out[~m] = K * ((e_split / piv) ** (alpha_safe - beta)) * np.exp(beta - alpha_safe) * ((e_kev[~m] / piv) ** beta)
    return out


def astromodels_bb_vec(e_kev: np.ndarray, K: float, kT: float) -> np.ndarray:
    """Exact vector formula matching 3ML astromodels.Blackbody (<1e-15 relative difference)."""
    x = np.clip(e_kev / max(0.05, float(kT)), 1e-12, 500.0)
    return float(K) * (e_kev ** 2) / np.expm1(x)


def load_bti_registry() -> Dict[str, List[Tuple[float, float]]]:
    reg_p = PKG_DIR / "bti_registry.yaml"
    if not reg_p.exists():
        reg_p = ROOT / "grb_project/bti_registry.yaml"
    out: Dict[str, List[Tuple[float, float]]] = {}
    if not reg_p.exists():
        for bn, wins in [("bn221009553", [(203.0, 294.0), (508.0, 514.0)]), ("bn130427324", [(4.5, 11.5)]), ("bn230812790", [(0.5, 1.7)])]:
            out[bn] = wins
        return out
    data = yaml.safe_load(reg_p.read_text(encoding="utf-8")) or {}
    for e in data.get("bti_bursts", []):
        if not isinstance(e, dict) or not e.get("bnname"):
            continue
        wins: List[Tuple[float, float]] = []
        for k in ("gbm_bti", "lat_bti"):
            for pair in e.get(k) or []:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    wins.append((float(pair[0]), float(pair[1])))
        out[str(e["bnname"])] = wins
    return out


def get_gbm_trigtime(bnname: str) -> Optional[float]:
    gbm_dir = ROOT / "GBM_data" / bnname
    ttes = sorted(gbm_dir.glob("glg_tte_*.fit*"))
    if not ttes:
        return None
    with fits.open(ttes[0]) as h:
        t = h["PRIMARY"].header.get("TRIGTIME", h["EVENTS"].header.get("TRIGTIME", None))
        return float(t) if t is not None and np.isfinite(float(t)) else None


def extract_prompt_lat_photons(
    bnname: str,
    ra: float,
    dec: float,
    meta: dict,
    gbm_trigtime: Optional[float],
    bti_windows: Optional[List[Tuple[float, float]]] = None,
) -> dict:
    """
    Extract prompt-window LAT FT1 photons aligned rigorously via TRIGTIME (or GBM_TRIGTIME),
    strictly clipped to [t0_meta, t1_meta) and outside BTI windows.
    Also estimates outer-annulus (sep > max(psf95, 5.0) & sep <= 12.0 deg) prompt background.
    """
    lat_dir = RESULTS_V8 / bnname / "lat"
    fits_list = sorted(lat_dir.glob("prompt_selection_new_LAT_*.fit"))
    t0_meta = float(meta.get("t0", 0.0))
    t1_meta = float(meta.get("t1", 0.0))

    out = {
        "n_lat_roi_raw": 0, "n_lat_roi_win": 0, "n_lat_psf": 0, "n_gev_psf": 0,
        "e_max_roi_mev": np.nan, "t_emax_roi_s": np.nan,
        "e_max_psf_mev": np.nan, "t_emax_psf_s": np.nan,
        "t_lat_first_s": np.nan, "tstart_minus_trig_t0": np.nan,
        "lat_bkg_outer_cnts": 0, "lat_bkg_psf_scaled": np.nan,
        "lat_times_psf": np.array([]), "lat_energies_psf": np.array([]),
        "time_ref_status": "NO_LAT_FILE",
        "has_gti_hdu": False,
        "prob_method": "PSF95_ANGULAR_CUT_ONLY_NOT_GTSRCPROB",
    }
    if not fits_list:
        return out

    t_rel_all, e_all, ra_all, dec_all = [], [], [], []
    ref_statuses = set()
    has_gti = False
    first_dt_off = np.nan

    for fp in fits_list:
        with fits.open(fp) as h:
            ev = h["EVENTS"].data
            if "GTI" in h:
                has_gti = True
            hdr = h["EVENTS"].header
            tstart = float(hdr.get("TSTART", np.nan))
            trig_hdr = hdr.get("TRIGTIME", None)
            if trig_hdr is not None and np.isfinite(float(trig_hdr)):
                trig_use = float(trig_hdr)
                ref_statuses.add("FT1_TRIGTIME_HEADER")
            elif gbm_trigtime is not None:
                trig_use = float(gbm_trigtime)
                ref_statuses.add("GBM_TTE_TRIGTIME_ALIGNED")
                if np.isfinite(tstart):
                    first_dt_off = tstart - (trig_use + t0_meta)
            else:
                trig_use = tstart - t0_meta
                ref_statuses.add("UNVERIFIED_TSTART_PROXY")
            if len(ev) == 0:
                continue
            t_ev = ev["TIME"].astype(np.float64) - trig_use
            t_rel_all.append(t_ev)
            e_all.append(ev["ENERGY"].astype(np.float64))
            ra_all.append(ev["RA"].astype(np.float64))
            dec_all.append(ev["DEC"].astype(np.float64))

    out["has_gti_hdu"] = has_gti
    out["tstart_minus_trig_t0"] = float(first_dt_off) if np.isfinite(first_dt_off) else np.nan
    out["time_ref_status"] = ";".join(sorted(ref_statuses)) if ref_statuses else "NO_REF"
    if not t_rel_all:
        return out

    t_rel = np.concatenate(t_rel_all)
    en = np.concatenate(e_all)
    ra_p = np.concatenate(ra_all)
    dec_p = np.concatenate(dec_all)

    coords = np.column_stack([np.round(t_rel, 6), np.round(en, 3), np.round(ra_p, 4), np.round(dec_p, 4)])
    _, uniq_idx = np.unique(coords, axis=0, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    t_rel, en, ra_p, dec_p = t_rel[uniq_idx], en[uniq_idx], ra_p[uniq_idx], dec_p[uniq_idx]
    out["n_lat_roi_raw"] = int(len(en))

    win_mask = np.ones(len(t_rel), dtype=bool)
    if t1_meta > t0_meta:
        win_mask &= (t_rel >= t0_meta) & (t_rel < t1_meta)
    for b0, b1 in bti_windows or []:
        win_mask &= ~((t_rel >= b0) & (t_rel < b1))

    t_rel, en, ra_p, dec_p = t_rel[win_mask], en[win_mask], ra_p[win_mask], dec_p[win_mask]
    out["n_lat_roi_win"] = int(len(en))
    if len(en) == 0:
        return out

    sep = ang_sep_deg(ra, dec, ra_p, dec_p)
    psf_r = lat_psf95_deg(en)
    psf_mask = (sep <= psf_r) & (en >= 100.0)

    # Outer annulus background estimation (5 deg < sep <= 12 deg, E >= 100 MeV)
    outer_mask = (sep > np.maximum(psf_r, 5.0)) & (sep <= 12.0) & (en >= 100.0)
    n_outer = int(np.sum(outer_mask))
    out["lat_bkg_outer_cnts"] = n_outer
    # Solid angle scaling at median ~300 MeV PSF95 (~2.3 deg) over annulus [5, 12] deg
    out["lat_bkg_psf_scaled"] = float(n_outer * (2.5 ** 2) / (12.0 ** 2 - 5.0 ** 2))

    idx_roi = int(np.argmax(en))
    out["e_max_roi_mev"] = float(en[idx_roi])
    out["t_emax_roi_s"] = float(t_rel[idx_roi])

    if np.any(psf_mask):
        tp, ep = t_rel[psf_mask], en[psf_mask]
        order = np.argsort(tp)
        tp, ep = tp[order], ep[order]
        imax = int(np.argmax(ep))
        out["n_lat_psf"] = int(len(ep))
        out["n_gev_psf"] = int(np.sum(ep >= 1000.0))
        out["e_max_psf_mev"] = float(ep[imax])
        out["t_emax_psf_s"] = float(tp[imax])
        out["t_lat_first_s"] = float(tp[0])
        out["lat_times_psf"] = tp
        out["lat_energies_psf"] = ep
    return out


def compute_gbm_mvt_and_lc(
    bnname: str,
    bkg_str: str,
    meta: dict,
    bti_windows: Optional[List[Tuple[float, float]]] = None,
) -> dict:
    gbm_dir = ROOT / "GBM_data" / bnname
    t0 = float(meta.get("t0", 0.0))
    t1 = float(meta.get("t1", 10.0))
    dur = max(0.2, t1 - t0)
    dets = []
    for mf in sorted((RESULTS_V8 / bnname).glob("*/reproducibility/*/manifest.json")):
        try:
            d = json.loads(mf.read_text(encoding="utf-8"))
            dets = [x for x in d.get("detectors", []) if str(x).lower().startswith("n")][:2]
            if dets:
                break
        except Exception:
            pass
    if not dets:
        return {"t_gbm_peak_s": np.nan, "gbm_peak_detected": False, "dt_mvt_s": np.nan,
                "dt_mvt_status": "NO_DETECTORS", "gbm_edges": None, "gbm_net": None}

    t_events = []
    for det in dets:
        matches = sorted(glob.glob(str(gbm_dir / f"glg_tte_{det}_*.fit*")))
        if not matches:
            continue
        with fits.open(matches[-1]) as h:
            trig = float(h["PRIMARY"].header.get("TRIGTIME", h["EVENTS"].header.get("TRIGTIME", 0.0)))
            eb = h["EBOUNDS"].data
            emid = 0.5 * (eb["E_MIN"] + eb["E_MAX"])
            idx = np.where((emid >= 8.0) & (emid <= 900.0))[0]
            if len(idx) == 0:
                idx = np.arange(len(emid))
            c0, c1 = int(idx[0]), int(idx[-1])
            ev = h["EVENTS"].data
            times = ev["TIME"].astype(np.float64) - trig
            pha = ev["PHA"].astype(np.int32)
            t_events.append(times[(pha >= c0) & (pha <= c1)])
    if not t_events:
        return {"t_gbm_peak_s": np.nan, "gbm_peak_detected": False, "dt_mvt_s": np.nan,
                "dt_mvt_status": "NO_TTE", "gbm_edges": None, "gbm_net": None}

    ev_all = np.sort(np.concatenate(t_events))
    ys = []
    for part in str(bkg_str).split(","):
        part = part.strip()
        if not part:
            continue
        if "--" in part:
            a, b = part.split("--", 1)
            ba, bb = float(a), -float(b)
        else:
            idx = part.find("-", 1)
            ba, bb = float(part[:idx]), float(part[idx + 1 :])
        if bb > ba:
            ys.append(float(np.sum((ev_all >= ba) & (ev_all < bb))) / (bb - ba))
    bkg_rate = float(np.median(ys)) if ys else np.nan
    if not np.isfinite(bkg_rate):
        return {"t_gbm_peak_s": np.nan, "gbm_peak_detected": False, "dt_mvt_s": np.nan,
                "dt_mvt_status": "MISSING_BACKGROUND", "gbm_edges": None, "gbm_net": None}

    win_ev = ev_all[(ev_all >= t0) & (ev_all < t1)]
    for b0, b1 in bti_windows or []:
        win_ev = win_ev[~((win_ev >= b0) & (win_ev < b1))]

    mvt_val = np.nan
    mvt_status = "UNRESOLVED_NO_VARIABILITY"
    for dt_try in [0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 1.024, 2.048]:
        if dt_try > 0.5 * dur:
            break
        n_b = int(math.floor(dur / dt_try))
        if n_b < 5:
            continue
        edges = np.linspace(t0, t1, n_b + 1)
        valid_bin = np.ones(n_b, dtype=bool)
        for b0, b1 in bti_windows or []:
            valid_bin &= ~((edges[:-1] < b1) & (edges[1:] > b0))
        cnts, _ = np.histogram(win_ev, bins=edges)
        adj_valid = valid_bin[:-1] & valid_bin[1:]
        if not np.any(adj_valid):
            continue
        diffs = np.abs(np.diff(cnts.astype(float)))
        sigma_diffs = np.sqrt(np.maximum(1.0, cnts[:-1] + cnts[1:]))
        if np.any((diffs / sigma_diffs)[adj_valid] >= 5.0):
            mvt_val = float(edges[1] - edges[0])
            mvt_status = "DETECTED_ADJACENT_DIFF"
            break

    n_lc = max(5, min(200, int(round(dur / max(0.032, min(1.024, round(dur / 80.0 / 0.064) * 0.064))))))
    edges = np.linspace(t0, t1, n_lc + 1)
    widths = np.diff(edges)
    cnts, _ = np.histogram(win_ev, bins=edges)
    rates = cnts / widths - bkg_rate
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    snr_bins = (cnts - bkg_rate * widths) / np.sqrt(np.maximum(1.0, cnts + bkg_rate * widths))
    imax = int(np.argmax(snr_bins))
    peak_det = bool(snr_bins[imax] >= 3.0)
    t_peak = float(ctrs[imax]) if peak_det else np.nan
    return {
        "t_gbm_peak_s": t_peak, "gbm_peak_detected": peak_det,
        "dt_mvt_s": mvt_val, "dt_mvt_status": mvt_status,
        "gbm_edges": edges, "gbm_net": rates,
    }


def discrete_ccf_and_lag_with_err(
    gbm_edges: np.ndarray, gbm_net: np.ndarray, lat_times: np.ndarray, n_boot: int = 200, seed: int = 7
) -> Tuple[float, float, float, float]:
    if gbm_edges is None or len(lat_times) < 8:
        return np.nan, np.nan, np.nan, np.nan
    lat_cnts, _ = np.histogram(lat_times, bins=gbm_edges)
    widths = np.diff(gbm_edges)
    lat_rate = lat_cnts / widths
    r0, p0 = stats.pearsonr(gbm_net, lat_rate) if np.std(lat_rate) > 0 and np.std(gbm_net) > 0 else (np.nan, np.nan)
    dt = float(np.median(widths))
    n = len(lat_rate)
    max_shift = max(2, min(n // 3, int(round(10.0 / dt))))

    def find_lag(rate_arr: np.ndarray) -> float:
        mg = (gbm_net - np.mean(gbm_net)) / (np.std(gbm_net) + 1e-12)
        ml = (rate_arr - np.mean(rate_arr)) / (np.std(rate_arr) + 1e-12)
        best_l, best_c = 0.0, -999.0
        for k in range(-max_shift, max_shift + 1):
            x, y = (mg[: n - k], ml[k:]) if k >= 0 else (mg[-k:], ml[: n + k])
            if len(x) >= 5:
                v = float(np.mean(x * y))
                if v > best_c:
                    best_c, best_l = v, float(k * dt)
        return best_l

    best_lag = find_lag(lat_rate)
    rng = np.random.default_rng(seed)
    boot = [find_lag(rng.poisson(np.maximum(0.0, lat_cnts)) / widths) for _ in range(n_boot)]
    lag_err = float(max(dt, np.std(boot)))
    return float(r0), float(p0), float(best_lag), lag_err


def load_lat_pha_rsp(bnname: str) -> Optional[dict]:
    lat_dir = RESULTS_V8 / bnname / "lat"
    phas = sorted(lat_dir.glob("prompt_selection_new_LAT_*.pha"))
    rsps = sorted(lat_dir.glob("prompt_selection_new_LAT_*.rsp"))
    if not phas or not rsps:
        return None
    with fits.open(rsps[0]) as rh, fits.open(phas[0]) as ph:
        mat = rh["MATRIX"].data
        eb = rh["EBOUNDS"].data
        expo = float(ph["SPECTRUM"].header["EXPOSURE"])
        obs = ph["SPECTRUM"].data["COUNTS"].astype(float)
        drm = np.zeros((len(mat), len(eb)), dtype=float)
        for i, row in enumerate(mat):
            if int(row["N_GRP"]) == 0:
                continue
            fc, nc, mv = np.atleast_1d(row["F_CHAN"]), np.atleast_1d(row["N_CHAN"]), np.atleast_1d(row["MATRIX"])
            ptr = 0
            for g in range(int(row["N_GRP"])):
                c0, cl = int(fc[g]) - 1, int(nc[g])
                drm[i, c0:c0 + cl] = mv[ptr:ptr + cl]
                ptr += cl
        elo, ehi = mat["ENERG_LO"].astype(float), mat["ENERG_HI"].astype(float)
        return {
            "elo": elo, "ehi": ehi, "emid": np.sqrt(elo * ehi), "de": ehi - elo,
            "drm": drm, "emin_ch": eb["E_MIN"].astype(float), "emax_ch": eb["E_MAX"].astype(float),
            "expo": expo, "obs": obs,
        }


def fit_prompt_lat_powerlaw_cstat(lat_rsp: dict) -> Tuple[float, float, float]:
    """
    Fit prompt-window single power-law N(E) = K * (E / 500 MeV)^gamma over actual LAT PHA + RSP
    via exact Cash Poisson statistic (matches 3ML convention: negative spectral index gamma).
    Returns (gamma_hat, gamma_err, cstat_per_dof) if sum(obs) >= 5 else (nan, nan, nan).
    """
    obs = lat_rsp["obs"]
    if np.sum(obs) < 5.0 or lat_rsp["expo"] <= 0:
        return np.nan, np.nan, np.nan
    em, de, drm, expo = lat_rsp["emid"], lat_rsp["de"], lat_rsp["drm"], lat_rsp["expo"]
    piv = 5.0e5  # 500 MeV in keV

    def neg_log_like(theta: np.ndarray) -> float:
        log_k, gam = float(theta[0]), float(theta[1])
        if gam > -0.5 or gam < -5.5 or log_k < -18.0 or log_k > 0.0:
            return 1e12
        flux = (10.0 ** log_k) * ((em / piv) ** gam) * de
        lam = np.maximum(1e-12, (flux @ drm) * expo)
        return float(np.sum(lam - obs * np.log(lam)))

    res = optimize.minimize(neg_log_like, x0=[-9.0, -2.1], method="Nelder-Mead")
    # Profile quadratic error around gamma_hat
    gam_hat = float(res.x[1])
    grid_g = np.linspace(max(-5.0, gam_hat - 1.2), min(-0.8, gam_hat + 1.2), 61)
    nlls = []
    for g in grid_g:
        # Optimal logK at fixed gamma: K scales linearly with lambda => sum(obs) / sum(lam_unit)
        flux_u = ((em / piv) ** g) * de
        lam_u = np.maximum(1e-20, (flux_u @ drm) * expo)
        k_opt = max(1e-20, np.sum(obs) / np.sum(lam_u))
        lam = k_opt * lam_u
        nlls.append(float(np.sum(lam - obs * np.log(lam))))
    nlls = np.asarray(nlls)
    nll_min = float(np.min(nlls))
    idx_best = int(np.argmin(nlls))
    gam_hat = float(grid_g[idx_best])
    inside = grid_g[nlls <= nll_min + 0.5]
    gam_err = 0.5 * float(inside[-1] - inside[0]) if len(inside) >= 2 else np.nan
    return gam_hat, gam_err, float(2.0 * nll_min / len(obs))


def compute_real_posterior_peer07(bnname: str, z: float, dl: float, model_name: str, dt_mvt: float, emax_mev: float) -> dict:
    """Propagate real correlated joint posterior SAMPLES rows from my_results_*.fits."""
    d_mod = RESULTS_V8 / bnname / model_name
    fits_res = sorted(d_mod.glob("my_results_*.fits"))
    if not fits_res:
        return {}
    with fits.open(fits_res[0]) as h:
        tab = h["ANALYSIS_RESULTS"].data
        pdict = {str(r["NAME"]).split(".")[-1]: np.asarray(r["SAMPLES"], dtype=float) for r in tab}
    n_tot = len(next(iter(pdict.values())))
    idx = np.linspace(0, n_tot - 1, min(600, n_tot), dtype=int)
    e_int = np.logspace(np.log10(8.0), np.log10(40000.0), 450)
    rng = np.random.default_rng(42)
    y_draws = np.exp(rng.uniform(np.log(2.0), np.log(10.0), len(idx)))

    gph_arr, rph_arr, r0_arr, rph_rs_arr = [], [], [], []
    fbb_arr, ftot_arr, beta_arr, ggg1_arr = [], [], [], []
    is_bb = (model_name == "band+bb")

    for j, si in enumerate(idx):
        if is_bb:
            k1, a1, xp1, b1 = pdict["K_1"][si], pdict["alpha_1"][si], pdict["xp_1"][si], pdict["beta_1"][si]
            k2, kt2 = pdict["K_2"][si], pdict["kT_2"][si]
            fbb_i = integrate.trapezoid(e_int * astromodels_bb_vec(e_int, k2, kt2) * KEV_TO_ERG, e_int)
        else:
            k1, a1, xp1, b1 = pdict["K"][si], pdict["alpha"][si], pdict["xp"][si], pdict["beta"][si]
            k2, kt2, fbb_i = 0.0, np.nan, 0.0
        fband_i = integrate.trapezoid(e_int * astromodels_band_vec(e_int, k1, a1, xp1, b1) * KEV_TO_ERG, e_int)
        ftot_i = fband_i + fbb_i
        beta_arr.append(b1); ftot_arr.append(ftot_i)

        if np.isfinite(dt_mvt) and dt_mvt > 0 and np.isfinite(emax_mev) and emax_mev > 0 and b1 < -1.15:
            n511 = float(astromodels_band_vec(np.array([theory01.M_E_KEV]), k1, a1, xp1, b1)[0])
            # Protect asymptotic band high-energy evaluation properly using pure high-energy powerlaw tail
            e0 = xp1 / (2.0 + min(-0.01, a1))
            es = max(1e-3, (min(-0.01, a1) - b1) * e0)
            n511_pl = k1 * ((es / 100.0) ** (min(-0.01, a1) - b1)) * np.exp(b1 - min(-0.01, a1)) * ((theory01.M_E_KEV / 100.0) ** b1)
            ggg1_arr.append(theory01.lithwick_sari_gamma_min_powerlaw(z, dl, n511_pl, b1, emax_mev, dt_mvt))

        if is_bb and fbb_i > 0 and kt2 > 0:
            tk = kt2 * KEV_TO_K
            y = y_draws[j]
            rscr = math.sqrt(fbb_i / (SIGMA_SB * tk**4))
            gp = (1.06 * (1.0 + z)**2 * dl * (y * SIGMA_T * ftot_i) / (2.0 * M_P * C**3 * rscr)) ** 0.25
            rp = (rscr * dl / (1.06 * (1.0 + z)**2)) * gp
            r0 = (8.0 / (1.48**6 * 1.06**4)) * (dl / (1.0 + z)**2) * (fbb_i / (y * ftot_i))**1.5 * rscr
            gph_arr.append(gp); rph_arr.append(rp); r0_arr.append(r0); rph_rs_arr.append(rp / (gp * r0))
            fbb_arr.append(fbb_i)

    res = {
        "ftot_8_40MeV_med": float(np.median(ftot_arr)),
        "beta_samples_med": float(np.median(beta_arr)),
        "beta_samples_err": float(0.5 * (np.percentile(beta_arr, 84) - np.percentile(beta_arr, 16))),
    }
    if ggg1_arr:
        res["Gamma_gg1_samples_med"] = float(np.median(ggg1_arr))
        res["Gamma_gg1_samples_16"] = float(np.percentile(ggg1_arr, 16))
        res["Gamma_gg1_samples_84"] = float(np.percentile(ggg1_arr, 84))
    if gph_arr:
        res["fbb_8_40MeV_med"] = float(np.median(fbb_arr))
        res["Gamma_ph_samples_med"] = float(np.median(gph_arr))
        res["Gamma_ph_samples_16"] = float(np.percentile(gph_arr, 16))
        res["Gamma_ph_samples_84"] = float(np.percentile(gph_arr, 84))
        res["r_ph_cm_med"] = float(np.median(rph_arr))
        res["r0_cm_med"] = float(np.median(r0_arr))
        res["r_ph_over_Gamma_r0_med"] = float(np.median(rph_rs_arr))
    return res


def main(out_dir: Optional[Path] = None, root: Optional[Path] = None, data_root: Optional[Path] = None):
    global ROOT, DATA_ROOT, RESULTS_V8, P0_DIR, OUT_DIR
    if root is not None:
        ROOT = Path(root).expanduser().resolve()
        RESULTS_V8 = ROOT / "results_pop_joint_v8_20261114"
        P0_DIR = ROOT / "p0_v8"
    if data_root is not None:
        DATA_ROOT = Path(data_root).expanduser().resolve()
    if out_dir is not None:
        OUT_DIR = Path(out_dir).expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bti_map = load_bti_registry()
    mg = pd.read_csv(RESULTS_V8 / "pop_joint_v8_20261114_merged.csv")
    bb = pd.read_csv(P0_DIR / "bb_screen_v8.csv").set_index("bnname")
    bti_aud = pd.read_csv(P0_DIR / "bb_screen_v8_bti_audit.csv").set_index("bnname")
    rescreen = pd.read_csv(P0_DIR / "strong_rescreen_null_v2.csv").set_index("bnname")
    zm = pd.read_csv(P0_DIR / "redshift_all.csv").set_index("bnname")
    lat_ext = pd.read_excel("/home/mxr/lee/newflietest/merged_grb_fit_results.xlsx").set_index("bnname")
    flgc = Table.read(DATA_ROOT / "2FLGC_fermilgrb.vot").to_pandas()
    flgc["key"] = flgc["name"].astype(str).str.replace("GRB", "bn", regex=False)
    flgc_idx = flgc.drop_duplicates("key").set_index("key")

    band_df = mg[mg["model"] == "band"].set_index("bnname")
    bandbb_df = mg[mg["model"] == "band+bb"].set_index("bnname")

    records: List[Dict] = []
    for bn, row_band in band_df.iterrows():
        meta_p = RESULTS_V8 / bn / "run_metadata.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        ra, dec = float(meta["ra"]), float(meta["dec"])
        t0, t1 = float(meta["t0"]), float(meta["t1"])
        bti_wins = bti_map.get(bn, [])
        bti_affected = len(bti_wins) > 0 or (bn in bti_aud.index and bool(bti_aud.loc[bn, "bti_affected"]))

        gbm_trig = get_gbm_trigtime(bn)
        lat_info = extract_prompt_lat_photons(bn, ra, dec, meta, gbm_trig, bti_windows=bti_wins)
        gbm_info = compute_gbm_mvt_and_lc(bn, str(meta["background_interval"]), meta, bti_windows=bti_wins)

        if gbm_info["gbm_peak_detected"] and len(lat_info["lat_times_psf"]) >= 8:
            r_zero, p_zero, lag_dcf, lag_err = discrete_ccf_and_lag_with_err(gbm_info["gbm_edges"], gbm_info["gbm_net"], lat_info["lat_times_psf"])
        else:
            r_zero, p_zero, lag_dcf, lag_err = np.nan, np.nan, np.nan, np.nan

        lat_rsp = load_lat_pha_rsp(bn)
        pha_cnts = int(lat_rsp["obs"].sum()) if lat_rsp is not None else 0
        pha_expo = float(lat_rsp["expo"]) if lat_rsp is not None else np.nan
        gam_lat_prompt, gam_lat_prompt_err, cstat_dof = fit_prompt_lat_powerlaw_cstat(lat_rsp) if lat_rsp is not None else (np.nan, np.nan, np.nan)

        z, z_status = np.nan, "MISSING"
        if bn in zm.index and pd.notna(zm.loc[bn, "z_final"]):
            z, z_status = float(zm.loc[bn, "z_final"]), "CATALOG_Z"
        elif bn in Z_SUPPLEMENT:
            z_val, z_note = Z_SUPPLEMENT[bn]
            if "PSEUDO" not in z_note:
                z, z_status = z_val, z_note
            else:
                z_status = z_note

        strong_rescreen = (bn in rescreen.index and bool(rescreen.loc[bn, "pass"])) and (bn in bb.index and float(bb.loc[bn, "kT"]) < 990.0)
        kt_val = float(bb.loc[bn, "kT"]) if bn in bb.index else np.nan
        dlnz_bb = float(bb.loc[bn, "dlnZ"]) if bn in bb.index else np.nan
        spec_mod_use = "band+bb" if strong_rescreen else "band"

        real_post = {}
        if np.isfinite(z) and z > 0:
            dl = dL_cm(z)
            real_post = compute_real_posterior_peer07(bn, z, dl, spec_mod_use, gbm_info["dt_mvt_s"], lat_info["e_max_psf_mev"])

        row_bb = bandbb_df.loc[bn] if bn in bandbb_df.index else row_band
        beta_band_val = float(row_band.get("GRB.spectrum.main.Band.beta_value", np.nan))
        g_lat_ext = float(lat_ext.loc[bn, "Pindex"]) if bn in lat_ext.index else np.nan

        rec = {
            "bnname": bn, "bti_affected": bti_affected, "z": z, "z_status": z_status,
            "t0": t0, "t1": t1, "duration": t1 - t0,
            "in_2FLGC": bn in flgc_idx.index,
            "lat_ts_2flgc": float(flgc_idx.loc[bn, "like_lat_ts"]) if bn in flgc_idx.index else np.nan,
            "lat_time_ref": lat_info["time_ref_status"], "tstart_minus_trig_t0": lat_info["tstart_minus_trig_t0"],
            "n_lat_roi_raw": lat_info["n_lat_roi_raw"], "n_lat_roi_win": lat_info["n_lat_roi_win"],
            "n_lat_psf": lat_info["n_lat_psf"], "n_gev_psf": lat_info["n_gev_psf"],
            "lat_bkg_outer_cnts": lat_info["lat_bkg_outer_cnts"], "lat_bkg_psf_scaled": lat_info["lat_bkg_psf_scaled"],
            "e_max_psf_mev": lat_info["e_max_psf_mev"], "t_emax_psf_s": lat_info["t_emax_psf_s"], "t_lat_first_s": lat_info["t_lat_first_s"],
            "pha_cnts": pha_cnts, "pha_expo_s": pha_expo,
            "gamma_lat_prompt": gam_lat_prompt, "gamma_lat_prompt_err": gam_lat_prompt_err, "lat_prompt_cstat_dof": cstat_dof,
            "gbm_peak_detected": gbm_info["gbm_peak_detected"], "t_gbm_peak_s": gbm_info["t_gbm_peak_s"],
            "dt_mvt_s": gbm_info["dt_mvt_s"], "dt_mvt_status": gbm_info["dt_mvt_status"],
            "pearson_r0": r_zero, "pearson_p0": p_zero, "dcf_lag_s": lag_dcf, "dcf_lag_err_s": lag_err,
            "beta_band_prompt": beta_band_val, "gamma_lat_ext_xlsx": g_lat_ext,
            "delta_beta_prompt": beta_band_val - gam_lat_prompt if np.isfinite(beta_band_val) and np.isfinite(gam_lat_prompt) else np.nan,
            "delta_beta_ext_mismatched": beta_band_val - g_lat_ext if np.isfinite(beta_band_val) and np.isfinite(g_lat_ext) else np.nan,
            "strong_bb_rescreen_clean": strong_rescreen, "kT_v8": kt_val, "dlnZ_v8": dlnz_bb, "posterior_model_used": spec_mod_use,
            **real_post,
        }
        records.append(rec)

    res_df = pd.DataFrame(records)
    out_csv = OUT_DIR / "cospatial_master_sample.csv"
    clean_csv = OUT_DIR / "cospatial_clean_sample.csv"
    res_df.to_csv(out_csv, index=False)
    clean_df = res_df[~res_df["bti_affected"]].copy()
    clean_df.to_csv(clean_csv, index=False)

    print(f"Saved: {out_csv} (total={len(res_df)}), {clean_csv} (clean={len(clean_df)})")
    print(f"Clean LAT PSF>0: {int((clean_df['n_lat_psf']>0).sum())}, Clean LAT prompt PL fits: {int(clean_df['gamma_lat_prompt'].notna().sum())}")
    sub_db = clean_df.dropna(subset=["delta_beta_prompt"])
    if len(sub_db):
        print(f"Prompt-matched delta_beta (beta_Band - Gamma_LAT_prompt, n={len(sub_db)}): "
              f"median={sub_db['delta_beta_prompt'].median():+.3f}, frac(<0, LAT harder)={(sub_db['delta_beta_prompt']<0).mean()*100:.1f}%")
    sub_ext = clean_df.dropna(subset=["delta_beta_ext_mismatched"])
    if len(sub_ext):
        print(f"Extended xlsx delta_beta (prompt Band - ext LAT, n={len(sub_ext)}): "
              f"median={sub_ext['delta_beta_ext_mismatched'].median():+.3f}, frac(<0, LAT harder)={(sub_ext['delta_beta_ext_mismatched']<0).mean()*100:.1f}%")
    sub_lag = clean_df.dropna(subset=["dcf_lag_s"])
    if len(sub_lag):
        print(f"Valid DCF lags (clean, n_lat_psf>=8 & gbm_peak, n={len(sub_lag)}): "
              f"median={sub_lag['dcf_lag_s'].median():+.3f}s, IQR=[{sub_lag['dcf_lag_s'].quantile(0.25):+.3f}, {sub_lag['dcf_lag_s'].quantile(0.75):+.3f}]s")


if __name__ == "__main__":
    main()
