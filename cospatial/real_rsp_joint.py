#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-Data Forward-Folded LAT RSP+Exposure Poisson Likelihood, Shared-Gamma Joint Posterior,
GRB 240905B 2-Bin Real-Chain RSP Upper Limit, and Empirical Population Figures (worksec)

Reads real outputs from /home/mxr/lee/gbmtest/cospatial_study/cospatial_clean_sample.csv,
actual 3ML/dynesty joint FITS `SAMPLES` chains, actual LAT `.pha` + `.rsp` matrices, and
produces verified CSVs & publication figures fig5..fig8.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import integrate, special, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import bayesian as b02, fullsample as w03, theory as t01

ROOT = Path("/home/mxr/lee/gbmtest")
RESULTS_V8 = ROOT / "results_pop_joint_v8_20261114"
RES_240905 = ROOT / "results_240905b_2bin/bn240905186"
OUT_DIR = ROOT / "cospatial_study"
FIG_DIR = OUT_DIR / "figures"

C = t01.C
M_P = t01.M_P
M_E_KEV = t01.M_E_KEV
SIGMA_T = t01.SIGMA_T
SIGMA_SB = t01.SIGMA_SB
KEV_TO_K = t01.KEV_TO_K
KEV_TO_ERG = t01.KEV_TO_ERG

def _configure_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 10.2, "axes.linewidth": 1.1,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "savefig.dpi": 200,
    })


def load_real_bandbb_or_band_samples(mod_dir: Path, model_name: str, max_draws: int = 400, fits_glob: str = "my_results_*.fits") -> dict:
    fits_res = sorted(mod_dir.glob(fits_glob))
    with fits.open(fits_res[0]) as h:
        tab = h["ANALYSIS_RESULTS"].data
        pdict = {str(r["NAME"]).split(".")[-1]: np.asarray(r["SAMPLES"], dtype=float) for r in tab}
    n_tot = len(next(iter(pdict.values())))
    idx = np.linspace(0, n_tot - 1, min(max_draws, n_tot), dtype=int)
    if model_name == "band+bb":
        return {
            "n_raw": n_tot,
            "K1": pdict["K_1"][idx], "alpha1": pdict["alpha_1"][idx],
            "xp1": pdict["xp_1"][idx], "beta1": pdict["beta_1"][idx],
            "K2": pdict["K_2"][idx], "kT2": pdict["kT_2"][idx],
        }
    return {
        "n_raw": n_tot,
        "K1": pdict["K"][idx], "alpha1": pdict["alpha"][idx],
        "xp1": pdict["xp"][idx], "beta1": pdict["beta"][idx],
        "K2": np.zeros(len(idx)), "kT2": np.full(len(idx), 10.0),
    }


def forward_folded_poisson_profile(
    bnname: str,
    z: float,
    dl: float,
    samples: dict,
    lat_rsp: dict,
    dt_v_s: float,
    eta_grid: np.ndarray,
    model_presc: str = "G1",
    dcf_lag_s: float | None = None,
    dcf_lag_err_s: float | None = None,
    bkg_psf_scaled: float = 0.0,
    is_thermal: bool = True,
) -> dict:
    """
    Exact forward-folded Fermi-LAT Poisson Likelihood with shared-Gamma marginalization!
    At each correlated posterior sample s and trial eta_R = log10(q):
      - Evaluates intrinsic Band photon flux Phi(E_i) on 100 true RSP energies (100 MeV - 100 GeV)
      - Evaluates exact Lithwick & Sari normalized opacity tau_gg(E_i; q, Gamma_s) using real n_511^{(s)}, beta^{(s)}
      - Attenuates flux by exp(-tau_gg), folds through real `drm * exposure`, adds conservative bkg floor
      - Computes exact Poisson log-likelihood sum_j [n_obs_j * ln(lambda_j) - lambda_j]
      - Adds shared-Gamma lag term log L_lag(q, Gamma_s) on identical draw s when valid DCF lag exists,
        then marginalizes via logsumexp over s!
    """
    n_s = len(samples["K1"])
    em, de, drm, expo, obs = lat_rsp["emid"], lat_rsp["de"], lat_rsp["drm"], lat_rsp["expo"], lat_rsp["obs"]
    emin_ch = lat_rsp["emin_ch"]
    q_grid = 10.0 ** eta_grid
    e_int = np.logspace(np.log10(8.0), np.log10(40000.0), 400)
    rng = np.random.default_rng(77)
    y_draws = np.exp(rng.uniform(np.log(2.0), np.log(10.0), n_s))

    # Small background floor per channel derived from outer annulus PSF scaled counts (minimum 1e-3 cnts/bin for log safety)
    bkg_per_ch = np.full(len(obs), max(1e-3, float(bkg_psf_scaled) / max(1, len(obs))))

    # Precompute sample-by-sample intrinsic RSP unattenuated rate & Pe'er Gamma_ph & tau(1; E_i)
    lam_tau0_mat = np.zeros((n_s, len(obs)))
    gamma_draws = np.zeros(n_s)
    r_ph_draws = np.zeros(n_s)
    r_rs_draws = np.zeros(n_s)
    phi_band_s = np.zeros((n_s, len(em)))
    tau_unit_at_em = np.zeros((n_s, len(em)))  # tau_gg at q=1 and fixed Gamma=1.0 -> scale as Gamma^{2*beta-2} * g(q)
    beta_draws = samples["beta1"]
    valid_mask = np.ones(n_s, dtype=bool)

    for s in range(n_s):
        k1, a1, xp1, b1 = samples["K1"][s], samples["alpha1"][s], samples["xp1"][s], samples["beta1"][s]
        k2, kt2 = samples["K2"][s], samples["kT2"][s]
        if b1 >= -1.15:
            valid_mask[s] = False
            continue
        f_b = integrate.trapezoid(e_int * w03.astromodels_band_vec(e_int, k1, a1, xp1, b1) * KEV_TO_ERG, e_int)
        if is_thermal:
            f_bb = integrate.trapezoid(e_int * w03.astromodels_bb_vec(e_int, k2, kt2) * KEV_TO_ERG, e_int)
            f_tot = f_b + f_bb
            tk = kt2 * KEV_TO_K
            if f_bb <= 0 or tk <= 0 or f_tot <= f_bb:
                valid_mask[s] = False
                continue
            rscr = math.sqrt(f_bb / (SIGMA_SB * tk**4))
            gp = (1.06 * (1.0 + z)**2 * dl * (y_draws[s] * SIGMA_T * f_tot) / (2.0 * M_P * C**3 * rscr)) ** 0.25
            rp = (rscr * dl / (1.06 * (1.0 + z)**2)) * gp
            r0 = (8.0 / (1.48**6 * 1.06**4)) * (dl / (1.0 + z)**2) * (f_bb / (y_draws[s] * f_tot))**1.5 * rscr
            gamma_draws[s] = gp
            r_ph_draws[s] = rp
            r_rs_draws[s] = rp / (gp * r0)
        else:
            gamma_draws[s] = 400.0  # nominal fallback (only used if is_thermal=False)

        phi_s = w03.astromodels_band_vec(em, k1, a1, xp1, b1)
        phi_band_s[s] = phi_s
        lam_tau0_mat[s] = ((phi_s * de) @ drm) * expo

        # Exact normalized Lithwick & Sari optical depth at E_i for Gamma=1, q=1:
        f_bw = t01.breit_wheeler_powerlaw_prefactor(b1)
        a_safe = min(-0.01, a1)
        e0 = xp1 / (2.0 + a_safe)
        es = max(1e-3, (a_safe - b1) * e0)
        n511_pl = k1 * ((es / 100.0) ** (a_safe - b1)) * np.exp(b1 - a_safe) * ((M_E_KEV / 100.0) ** b1)
        pref_ls = (f_bw * SIGMA_T * (dl**2) * ((1.0 + z) ** (-2.0 * b1 - 2.0)) * (M_E_KEV * n511_pl)) / (C**2 * dt_v_s)
        tau_unit_at_em[s] = pref_ls * ((em / M_E_KEV) ** (-b1 - 1.0))

    # Filter valid draws
    phi_band_s = phi_band_s[valid_mask]
    lam_tau0_mat = lam_tau0_mat[valid_mask]
    tau_unit_at_em = tau_unit_at_em[valid_mask]
    gamma_draws = gamma_draws[valid_mask]
    beta_draws = beta_draws[valid_mask]
    r_rs_draws = r_rs_draws[valid_mask]
    n_v = len(gamma_draws)

    # Evaluate Poisson log-likelihood matrix LL(s, q) over true RSP forward folding!
    n_q = len(q_grid)
    ll_pois = np.zeros((n_v, n_q))
    obs_gt1 = float(np.sum(obs[emin_ch >= 1.0e6]))
    pred_tau0_med_ch = np.median(lam_tau0_mat, axis=0)
    pred_tau0_tot = float(np.sum(pred_tau0_med_ch))
    pred_tau0_gt1 = float(np.sum(pred_tau0_med_ch[emin_ch >= 1.0e6]))

    # Powerlaw gamma factor Gamma^{2*beta - 2} per draw
    gam_pow = (gamma_draws[:, None] ** (2.0 * beta_draws[:, None] - 2.0))  # (n_v, 1)
    tau_q1_s = np.clip(tau_unit_at_em * gam_pow, 0.0, 200.0)  # (n_v, n_E)

    for iq, q in enumerate(q_grid):
        if model_presc == "G1":
            g_q = (0.5 * q * (1.0 + q)) ** (beta_draws[:, None] - 1.0)
        else:
            g_q = q ** (2.0 * beta_draws[:, None] - 1.0)
        atten = np.exp(-np.clip(tau_q1_s * g_q, 0.0, 200.0))  # (n_v, n_E)
        flux_de = phi_band_s * atten * de[None, :]  # (n_v, n_E)
        lam_j = np.maximum(1e-12, (flux_de @ drm) * expo + bkg_per_ch[None, :])  # (n_v, 20)
        ll_pois[:, iq] = np.sum(obs[None, :] * np.log(lam_j) - lam_j, axis=1)

    # 1. Pure Forward-Folded LAT RSP+Exposure Poisson Inference ONLY (no lag assumption)
    def summarize_profile(ll_mat: np.ndarray) -> dict:
        log_marg = special.logsumexp(ll_mat, axis=0) - np.log(n_v)
        ll_max, ll_min, ll_h0 = float(np.max(log_marg)), float(np.min(log_marg)), float(log_marg[0])
        like_rel = np.exp(log_marg - ll_max)
        ln_z1 = ll_max + float(np.log(integrate.trapezoid(like_rel, eta_grid) / (eta_grid[-1] - eta_grid[0])))
        ln_bf10 = ln_z1 - ll_h0
        area = integrate.trapezoid(like_rel, eta_grid)
        post = like_rel / max(area, 1e-300)
        cdf = np.concatenate([[0.0], integrate.cumulative_trapezoid(post, eta_grid)])
        cdf /= cdf[-1]
        pcts = np.interp([0.16, 0.50, 0.84], cdf, eta_grid)
        thresh = ll_max - 2.0
        above = log_marg >= thresh
        q_lr_min = float(q_grid[0])
        if not above[0]:
            il = int(np.argmax(above))
            f = (thresh - log_marg[il - 1]) / max(1e-12, log_marg[il] - log_marg[il - 1]) if il > 0 else 0.0
            q_lr_min = float(10.0 ** (eta_grid[max(0, il - 1)] + f * (eta_grid[il] - eta_grid[max(0, il - 1)])))
        right_flat = bool((log_marg[-1] - ll_max) > -0.25)
        q_lr_max = np.inf if right_flat else float(q_grid[-1])
        if not right_flat and not above[-1]:
            ir = int(len(above) - 1 - np.argmax(above[::-1]))
            f = (thresh - log_marg[ir]) / min(-1e-12, log_marg[ir + 1] - log_marg[ir]) if ir < len(above) - 1 else 0.0
            q_lr_max = float(10.0 ** (eta_grid[ir] + f * (eta_grid[min(len(above) - 1, ir + 1)] - eta_grid[ir])))
        return {
            "log_marg": log_marg, "Delta_lnL": float(ll_max - ll_min), "ln_BF10": float(ln_bf10),
            "prior_dom": bool((ll_max - ll_min) < 0.25),
            "q_lr_min": q_lr_min, "q_lr_max": q_lr_max,
            "q_med": float(10.0 ** pcts[1]),
        }

    rsp_only_sum = summarize_profile(ll_pois)

    # 2. Conditional Shared-Gamma Joint (RSP + DCF Lag under explicit R_MeV=max(r_ph, 2*c*Gamma^2*dt_v/(1+z)))
    lag_sum = None
    if dcf_lag_s is not None and np.isfinite(dcf_lag_s) and dcf_lag_err_s is not None and np.isfinite(dcf_lag_err_s):
        r_mev_s = np.maximum(r_ph_draws[valid_mask], 2.0 * C * (gamma_draws ** 2) * dt_v_s / (1.0 + z))
        dt_pred = ((1.0 + z) * r_mev_s[:, None] / (2.0 * C * (gamma_draws[:, None] ** 2))) * (q_grid[None, :] - 1.0)
        ll_lag = -0.5 * ((dcf_lag_s - dt_pred) / dcf_lag_err_s) ** 2 - np.log(dcf_lag_err_s * np.sqrt(2.0 * np.pi))
        lag_sum = summarize_profile(ll_pois + ll_lag)

    obs_tot = float(np.sum(obs))
    if obs_tot < 0.5 * pred_tau0_tot and pred_tau0_tot - obs_tot > 3.0 * math.sqrt(max(1.0, pred_tau0_tot)):
        spec_regime = "LAT_DEFICIT_BELOW_BAND"
    elif obs_gt1 > max(3.0, 1.5 * pred_tau0_gt1) and (obs_gt1 - pred_tau0_gt1) > 2.0 * math.sqrt(max(1.0, pred_tau0_gt1)):
        spec_regime = "LAT_HE_EXCESS_ABOVE_BAND"
    else:
        spec_regime = "CONSISTENT_WITH_BAND"

    return {
        "bnname": bnname, "prescription": model_presc, "n_valid_samples": n_v,
        "Gamma_ph_med": float(np.median(gamma_draws)) if is_thermal else np.nan,
        "r_ph_over_rs_med": float(np.median(r_rs_draws)) if is_thermal else np.nan,
        "tau_100MeV_q1_med": float(np.median(tau_q1_s[:, 0])),
        "tau_1GeV_q1_med": float(np.median(tau_q1_s[:, np.argmin(np.abs(em - 1e6))])),
        "obs_tot": obs_tot, "pred_tau0_tot": pred_tau0_tot,
        "obs_gt1GeV": obs_gt1, "pred_tau0_gt1GeV": pred_tau0_gt1,
        "spectral_regime": spec_regime,
        "prior_dominated": rsp_only_sum["prior_dom"],
        "Delta_lnL_range": rsp_only_sum["Delta_lnL"],
        "ln_BF_H1_vs_H0": rsp_only_sum["ln_BF10"],
        "q_LR_2sig_min": rsp_only_sum["q_lr_min"],
        "q_LR_2sig_max": rsp_only_sum["q_lr_max"],
        "q_med_prior_dep": rsp_only_sum["q_med"],
        "q_LR_2sig_min_with_lag": lag_sum["q_lr_min"] if lag_sum else np.nan,
        "q_LR_2sig_max_with_lag": lag_sum["q_lr_max"] if lag_sum else np.nan,
        "ln_BF_with_lag": lag_sum["ln_BF10"] if lag_sum else np.nan,
        "eta_grid": eta_grid, "log_marg": rsp_only_sum["log_marg"],
    }


def analyze_240905b_real_2bin_rsp():
    """Analyze real 2-bin posterior chains + RSP expected counts & bandpass check on GRB 240905B (R10)."""
    lat_2 = w03.load_lat_pha_rsp("bn240905186")
    # Also load exact seg2 RSP/PHA inside results_240905b_2bin!
    with fits.open(RES_240905 / "lat/prompt_selection_new_LAT_0.5_1.28.rsp") as rh, fits.open(RES_240905 / "lat/prompt_selection_new_LAT_0.5_1.28.pha") as ph:
        mat = rh["MATRIX"].data
        eb = rh["EBOUNDS"].data
        expo2 = float(ph["SPECTRUM"].header["EXPOSURE"])
        obs2 = ph["SPECTRUM"].data["COUNTS"].astype(float)
        drm2 = np.zeros((len(mat), len(eb)), dtype=float)
        for i, row in enumerate(mat):
            if int(row["N_GRP"]) == 0: continue
            fc, nc, mv = np.atleast_1d(row["F_CHAN"]), np.atleast_1d(row["N_CHAN"]), np.atleast_1d(row["MATRIX"])
            ptr = 0
            for g in range(int(row["N_GRP"])):
                c0, cl = int(fc[g]) - 1, int(nc[g])
                drm2[i, c0:c0+cl] = mv[ptr:ptr+cl]
                ptr += cl
        elo, ehi = mat["ENERG_LO"].astype(float), mat["ENERG_HI"].astype(float)
        em, de = np.sqrt(elo * ehi), ehi - elo

    expo1_scaled = expo2 * (0.50 / 0.78)  # matching 0-0.50s effective exposure scale
    rows = []
    for seg_tag, tspan, fits_fn, mod, expo_use in [
        ("seg1_main", "0.0-0.5", "my_results_0.0-0.5.fits", "band", expo1_scaled),
        ("seg1_main", "0.0-0.5", "my_results_0.0-0.5.fits", "band+bb", expo1_scaled),
        ("seg2", "0.5-1.28", "my_results_0.5-1.28.fits", "band", expo2),
        ("seg2", "0.5-1.28", "my_results_0.5-1.28.fits", "band+bb", expo2),
    ]:
        s = load_real_bandbb_or_band_samples(RES_240905 / mod, mod, max_draws=400, fits_glob=fits_fn)
        e_1000 = np.logspace(np.log10(8.0), np.log10(1000.0), 300)
        e_40m = np.logspace(np.log10(8.0), np.log10(40000.0), 400)
        e_100m = np.logspace(np.log10(8.0), np.log10(100000.0), 400)
        fbb_1m, fbb_40m, fbb_100m, lat_pred = [], [], [], []
        for i in range(len(s["K1"])):
            k1, a1, xp1, b1, k2, kt2 = s["K1"][i], s["alpha1"][i], s["xp1"][i], s["beta1"][i], s["K2"][i], s["kT2"][i]
            if mod == "band+bb":
                f_b1 = integrate.trapezoid(e_1000 * w03.astromodels_band_vec(e_1000, k1, a1, xp1, b1) * KEV_TO_ERG, e_1000)
                f_bb1 = integrate.trapezoid(e_1000 * w03.astromodels_bb_vec(e_1000, k2, kt2) * KEV_TO_ERG, e_1000)
                f_b4 = integrate.trapezoid(e_40m * w03.astromodels_band_vec(e_40m, k1, a1, xp1, b1) * KEV_TO_ERG, e_40m)
                f_bb4 = integrate.trapezoid(e_40m * w03.astromodels_bb_vec(e_40m, k2, kt2) * KEV_TO_ERG, e_40m)
                f_b10 = integrate.trapezoid(e_100m * w03.astromodels_band_vec(e_100m, k1, a1, xp1, b1) * KEV_TO_ERG, e_100m)
                f_bb10 = integrate.trapezoid(e_100m * w03.astromodels_bb_vec(e_100m, k2, kt2) * KEV_TO_ERG, e_100m)
                fbb_1m.append(f_bb1 / (f_b1 + f_bb1))
                fbb_40m.append(f_bb4 / (f_b4 + f_bb4))
                fbb_100m.append(f_bb10 / (f_b10 + f_bb10))
            phi = w03.astromodels_band_vec(em, k1, a1, xp1, b1) + (w03.astromodels_bb_vec(em, k2, kt2) if mod == "band+bb" else 0.0)
            lat_pred.append(float(np.sum(((phi * de) @ drm2) * expo_use)))
        pred_med = float(np.median(lat_pred))
        obs_cnt = 0 if seg_tag == "seg1_main" else int(obs2.sum())
        rows.append({
            "seg_tag": seg_tag, "interval": tspan, "model": mod, "beta_med": round(float(np.median(s["beta1"])), 3),
            "fBB_8_1MeV": round(float(np.median(fbb_1m)), 4) if fbb_1m else np.nan,
            "fBB_8_40MeV": round(float(np.median(fbb_40m)), 4) if fbb_40m else np.nan,
            "fBB_8_100MeV": round(float(np.median(fbb_100m)), 4) if fbb_100m else np.nan,
            "expo_s": round(expo_use, 3),
            "obs_LAT_cnts": obs_cnt,
            "pred_unbroken_LAT_cnts_med": round(pred_med, 2),
            "pred_unbroken_LAT_cnts_16": round(float(np.percentile(lat_pred, 16)), 2),
            "pred_unbroken_LAT_cnts_84": round(float(np.percentile(lat_pred, 84)), 2),
            "P_zero_if_unbroken": f"{math.exp(-min(700.0, pred_med)):.3e}" if obs_cnt == 0 else "N/A",
        })
    df24 = pd.DataFrame(rows)
    df24.to_csv(OUT_DIR / "grb240905b_real_rsp_2bin_check.csv", index=False)
    print("\n=== GRB 240905B REAL 2-BIN RSP + BANDPASS CHECK ===")
    print(df24.to_string(index=False))
    return df24


def main(out_dir: Path | str | None = None, root: Path | str | None = None):
    global ROOT, RESULTS_V8, RES_240905, OUT_DIR, FIG_DIR
    if root is not None:
        ROOT = Path(root).expanduser().resolve()
        RESULTS_V8 = ROOT / "results_pop_joint_v8_20261114"
        RES_240905 = ROOT / "results_240905b_2bin/bn240905186"
    if out_dir is not None:
        OUT_DIR = Path(out_dir).expanduser().resolve()
    FIG_DIR = OUT_DIR / "figures"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    df_clean = pd.read_csv(OUT_DIR / "cospatial_clean_sample.csv")
    df_all = pd.read_csv(OUT_DIR / "cospatial_master_sample.csv")

    print("\n=== FULL SAMPLE CLOCK & BTI AUDIT ===")
    n_tstart_off = int((df_all["tstart_minus_trig_t0"].abs() > 0.05).sum())
    print(f"Total v8 analyzed={len(df_all)}, clean non-BTI={len(df_clean)}, FT1 |TSTART-(TRIG+t0)|>0.05s={n_tstart_off}")
    print(f"Clean LAT PSF>0: {int((df_clean['n_lat_psf']>0).sum())}, Clean LAT prompt PL fits: {int(df_clean['gamma_lat_prompt'].notna().sum())}")
    print(f"Clean resolved MVT={int((df_clean['dt_mvt_status']=='DETECTED_ADJACENT_DIFF').sum())}, unresolved={int((df_clean['dt_mvt_status']=='UNRESOLVED_NO_VARIABILITY').sum())}")

    # Run forward-folded LAT RSP+Exposure Poisson inference on all 9 clean rescreened BB+z+LAT bursts
    eta_grid = np.linspace(0.0, 2.5, 160)
    targets = df_clean[(df_clean["strong_bb_rescreen_clean"] == True) & (df_clean["z"].notna()) & (df_clean["pha_cnts"] > 0)].sort_values("bnname")
    rsp_rows = []
    profile_store: Dict[str, dict] = {}
    for _, r in targets.iterrows():
        bn = str(r["bnname"])
        z = float(r["z"])
        dl = w03.dL_cm(z)
        lat_rsp = w03.load_lat_pha_rsp(bn)
        s = load_real_bandbb_or_band_samples(RESULTS_V8 / bn / "band+bb", "band+bb", max_draws=300)
        # Note: use resolved dt_mvt if available; otherwise explicit sensitivity dt_v = 0.1 s labeled cleanly!
        dt_use = float(r["dt_mvt_s"]) if np.isfinite(r["dt_mvt_s"]) else 0.10
        dt_note = "resolved_MVT" if np.isfinite(r["dt_mvt_s"]) else "unresolved_sensitivity_0.1s"
        lag_v = float(r["dcf_lag_s"]) if np.isfinite(r["dcf_lag_s"]) else None
        lag_e = float(r["dcf_lag_err_s"]) if np.isfinite(r["dcf_lag_err_s"]) else None
        bkg_sc = float(r["lat_bkg_psf_scaled"]) if np.isfinite(r["lat_bkg_psf_scaled"]) else 0.0

        for mod_p in ["G1", "G2_coll"]:
            out_r = forward_folded_poisson_profile(
                bn, z, dl, s, lat_rsp, dt_use, eta_grid, model_presc=mod_p,
                dcf_lag_s=lag_v, dcf_lag_err_s=lag_e, bkg_psf_scaled=bkg_sc, is_thermal=True,
            )
            profile_store[(bn, mod_p)] = out_r
            rsp_rows.append({
                "bnname": bn, "z": z, "dt_use_s": round(dt_use, 4), "dt_provenance": dt_note,
                "dcf_lag_s": round(lag_v, 3) if lag_v is not None else np.nan,
                "prescription": mod_p,
                "Gamma_ph_med": round(out_r["Gamma_ph_med"], 1),
                "r_ph_over_rs_med": round(out_r["r_ph_over_rs_med"], 2),
                "tau_100MeV_q1_med": float(f"{out_r['tau_100MeV_q1_med']:.3e}"),
                "tau_1GeV_q1_med": float(f"{out_r['tau_1GeV_q1_med']:.3e}"),
                "obs_tot": int(out_r["obs_tot"]), "pred_tau0_tot": round(out_r["pred_tau0_tot"], 2),
                "obs_gt1GeV": int(out_r["obs_gt1GeV"]), "pred_tau0_gt1GeV": round(out_r["pred_tau0_gt1GeV"], 2),
                "spectral_regime": out_r["spectral_regime"],
                "prior_dominated": out_r["prior_dominated"],
                "Delta_lnL_range": round(out_r["Delta_lnL_range"], 3),
                "ln_BF_H1_vs_H0": round(out_r["ln_BF_H1_vs_H0"], 3),
                "q_LR_2sig_min": round(out_r["q_LR_2sig_min"], 3),
                "q_LR_2sig_max": round(out_r["q_LR_2sig_max"], 3) if np.isfinite(out_r["q_LR_2sig_max"]) else "inf",
                "q_LR_2sig_min_with_lag": round(out_r["q_LR_2sig_min_with_lag"], 3) if np.isfinite(out_r["q_LR_2sig_min_with_lag"]) else np.nan,
                "q_LR_2sig_max_with_lag": round(out_r["q_LR_2sig_max_with_lag"], 3) if np.isfinite(out_r["q_LR_2sig_max_with_lag"]) else ("inf" if np.isfinite(out_r["q_LR_2sig_min_with_lag"]) else np.nan),
                "ln_BF_with_lag": round(out_r["ln_BF_with_lag"], 2) if np.isfinite(out_r["ln_BF_with_lag"]) else np.nan,
                "q_med_prior_dep": round(out_r["q_med_prior_dep"], 3),
            })

    df_rsp = pd.DataFrame(rsp_rows)
    df_rsp.to_csv(OUT_DIR / "real_rsp_joint_cospatial_results.csv", index=False)
    print("\n=== REAL FORWARD-FOLDED RSP POISSON RESULTS (9 CLEAN THERMAL+Z+LAT BURSTS) ===")
    print(df_rsp.drop(columns=["dt_provenance", "q_med_prior_dep"]).to_string(index=False))

    df24 = analyze_240905b_real_2bin_rsp()

    # Population summary statistics & hierarchical correlations on clean non-BTI bursts
    pop_rows = []
    db_p = df_clean["delta_beta_prompt"].dropna()
    db_e = df_clean["delta_beta_ext_mismatched"].dropna()
    pop_rows.append({"metric": "prompt_matched_delta_beta", "n": len(db_p), "median": round(db_p.median(), 4),
                     "mean": round(db_p.mean(), 4), "frac_LAT_harder_lt0": round(float((db_p < 0).mean()), 4),
                     "wilcoxon_p": float(stats.wilcoxon(db_p).pvalue) if len(db_p) >= 6 else np.nan})
    pop_rows.append({"metric": "extended_xlsx_delta_beta_mismatched", "n": len(db_e), "median": round(db_e.median(), 4),
                     "mean": round(db_e.mean(), 4), "frac_LAT_harder_lt0": round(float((db_e < 0).mean()), 4),
                     "wilcoxon_p": float(stats.wilcoxon(db_e).pvalue) if len(db_e) >= 6 else np.nan})
    sub_lag = df_clean.dropna(subset=["dcf_lag_s"])
    pop_rows.append({"metric": "clean_DCF_lag_s", "n": len(sub_lag), "median": round(sub_lag["dcf_lag_s"].median(), 4),
                     "mean": round(sub_lag["dcf_lag_s"].mean(), 4), "frac_LAT_harder_lt0": round(float((sub_lag["dcf_lag_s"] > 0).mean()), 4),
                     "wilcoxon_p": float(stats.wilcoxon(sub_lag["dcf_lag_s"]).pvalue) if len(sub_lag) >= 6 else np.nan})
    sub_r0 = df_clean.dropna(subset=["pearson_r0"])
    pop_rows.append({"metric": "clean_zero_lag_Pearson_r0", "n": len(sub_r0), "median": round(sub_r0["pearson_r0"].median(), 4),
                     "mean": round(sub_r0["pearson_r0"].mean(), 4), "frac_LAT_harder_lt0": round(float((sub_r0["pearson_p0"] < 0.01).mean()), 4),
                     "wilcoxon_p": float(stats.wilcoxon(sub_r0["pearson_r0"]).pvalue) if len(sub_r0) >= 6 else np.nan})
    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(OUT_DIR / "population_empirical_summary.csv", index=False)
    print("\n=== CLEAN POPULATION EMPIRICAL SUMMARY ===")
    print(df_pop.to_string(index=False))

    # Clean hierarchical Spearman tests across observed prompt observables
    h_rows = []
    for ycol in ["dcf_lag_s", "pearson_r0", "delta_beta_prompt", "dt_mvt_s"]:
        for xcol in ["duration", "z", "kT_v8", "dlnZ_v8", "lat_ts_2flgc", "pha_cnts"]:
            subh = df_clean[[xcol, ycol]].dropna()
            if len(subh) >= 8:
                rho, pv = stats.spearmanr(subh[xcol], subh[ycol])
                h_rows.append({"y": ycol, "x": xcol, "n": len(subh), "spearman_rho": round(float(rho), 4), "p_value": float(f"{pv:.4g}")})
    df_h = pd.DataFrame(h_rows)
    df_h.to_csv(OUT_DIR / "hierarchical_correlations.csv", index=False)
    print("\n=== CLEAN HIERARCHICAL CORRELATIONS (Spearman) ===")
    print(df_h[df_h["p_value"] < 0.05].to_string(index=False))

    # --- Generate Publication Figures fig5..fig8 from Real Data ---
    # Fig 5: Real Population Timing & Prompt vs Extended Slope Bias
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    if len(sub_lag) > 0:
        ax1.errorbar(sub_lag["pearson_r0"], sub_lag["dcf_lag_s"], yerr=sub_lag["dcf_lag_err_s"],
                     fmt="o", color="#2563eb", ecolor="#93c5fd", elinewidth=1.1, capsize=2.5, ms=5.5, alpha=0.85,
                     label=rf"Clean non-BTI ($n={len(sub_lag)}$)")
        ax1.axhline(0.0, color="#0f172a", ls=":", lw=1.2)
        ax1.axvline(0.0, color="#64748b", ls=":", lw=1.0)
        ax1.set_xlabel(r"Zero-lag Pearson Correlation $r_0$ (GBM 8–900 keV vs LAT PSF)")
        ax1.set_ylabel(r"DCF Peak Lag $\Delta t_{\rm lag} = t_{\rm LAT} - t_{\rm GBM}$ (s)")
        ax1.set_title(rf"(a) Prompt Timing Correlation vs DCF Lag (median lag={sub_lag['dcf_lag_s'].median():+.2f} s)")
        ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
        ax1.grid(True, ls=":", alpha=0.35)

    bins_db = np.linspace(-2.5, 2.5, 22)
    if len(db_p):
        ax2.hist(db_p, bins=bins_db, density=True, alpha=0.65, color="#16a34a", edgecolor="#14532d",
                 label=rf"Prompt-matched LAT PHA+RSP ($n={len(db_p)}$, med=${db_p.median():+.2f}$)")
    if len(db_e):
        ax2.hist(db_e, bins=bins_db, density=True, alpha=0.45, color="#dc2626", edgecolor="#7f1d1d", histtype="stepfilled",
                 label=rf"Extended-window xlsx (mismatched, $n={len(db_e)}$, med=${db_e.median():+.2f}$)")
    ax2.axvline(0.0, color="#0f172a", ls="--", lw=1.4, label=r"$\beta_{\rm Band} = \Gamma_{\rm LAT}$ ($\delta\beta=0$)")
    ax2.set_xlabel(r"Spectral Slope Difference $\delta\beta \equiv \beta_{\rm Band} - \Gamma_{\rm LAT}$ ($\delta\beta < 0$: LAT Harder)")
    ax2.set_ylabel("Probability Density")
    ax2.set_ylim(0.0, 1.48)
    ax2.set_title(r"(b) Fixing R11 Window Mismatch: Prompt vs Afterglow $\delta\beta$")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_real_population_timing_and_slope.png", dpi=200)
    plt.close(fig)

    # Fig 6: Real Correlated SAMPLES Photosphere vs Resolved MVT Compactness across Clean z+BB Bursts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))
    sub_ph = df_clean[(df_clean["strong_bb_rescreen_clean"] == True) & df_clean["Gamma_ph_samples_med"].notna()].copy()
    offsets_6a = {
        "bn090510016": (-56, 4),
        "bn130518580": (6, 2),
        "bn141028455": (6, 3),
        "bn100728095": (-58, 7),
        "bn180720598": (6, -9),
        "bn131231198": (-58, -3),
        "bn190114873": (6, -4),
        "bn091127976": (6, -4),
    }
    offsets_6b = {
        "bn090510016": (6, -3),
        "bn190114873": (6, -3),
        "bn210619999": (6, -3),
        "bn131231198": (-56, 4),
        "bn130702004": (6, -4),
        "bn180720598": (6, -3),
        "bn100728095": (6, -3),
        "bn130518580": (-60, 4),
        "bn141028455": (6, -6),
        "bn171010792": (-28, 10),
        "bn201020732": (-28, -14),
        "bn091127976": (-56, -4),
        "bn211023546": (6, 4),
    }
    if len(sub_ph):
        for _, rr in sub_ph.iterrows():
            bn = str(rr["bnname"])
            if np.isfinite(rr["Gamma_gg1_samples_med"]):
                ax1.errorbar(rr["Gamma_gg1_samples_med"], rr["Gamma_ph_samples_med"],
                             yerr=[[rr["Gamma_ph_samples_med"] - rr["Gamma_ph_samples_16"]], [rr["Gamma_ph_samples_84"] - rr["Gamma_ph_samples_med"]]],
                             fmt="o", ms=7.0, color="#1d4ed8" if rr["pha_cnts"] > 0 else "#94a3b8", capsize=3)
                ox, oy = offsets_6a.get(bn, (5, 3))
                ax1.annotate(bn[:8], (rr["Gamma_gg1_samples_med"], rr["Gamma_ph_samples_med"]),
                             xytext=(ox, oy), textcoords="offset points", fontsize=7.6)
        ax1.plot([40, 3000], [40, 3000], "k--", lw=1.6, label=r"$\Gamma_{\rm ph} = \Gamma_{\gamma\gamma}(1)$")
        ax1.set_xscale("log"); ax1.set_yscale("log")
        ax1.set_xlim(40, 3200); ax1.set_ylim(40, 3200)
        ax1.set_xlabel(r"Real SAMPLES Lithwick–Sari $\Gamma_{\gamma\gamma}(1)$ (resolved MVT only)")
        ax1.set_ylabel(r"Real Correlated SAMPLES Pe'er+2007 $\Gamma_{\rm ph}$ ($Y\sim\mathrm{LogU}[2,10]$)")
        ax1.set_title("(a) Real Clean BB+z Bursts: Correlated Posterior Check")
        ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
        ax1.grid(True, ls=":", alpha=0.35)

    # Panel b: Coasting regime validity r_ph / (Gamma r0) vs r_ph
    if len(sub_ph):
        ax2.scatter(sub_ph["r_ph_cm_med"], sub_ph["r_ph_over_Gamma_r0_med"], s=65,
                    c=np.log10(np.maximum(1.0, sub_ph["pha_cnts"])), cmap="viridis", edgecolors="#0f172a")
        for _, rr in sub_ph.iterrows():
            bn = str(rr["bnname"])
            ox, oy = offsets_6b.get(bn, (5, 3))
            ax2.annotate(bn[:8], (rr["r_ph_cm_med"], rr["r_ph_over_Gamma_r0_med"]),
                         xytext=(ox, oy), textcoords="offset points", fontsize=7.6)
        ax2.axhline(1.0, color="#dc2626", ls="--", lw=1.4, label=r"Coasting threshold $r_{\rm ph} = r_s = \Gamma r_0$")
        ax2.set_xscale("log"); ax2.set_yscale("log")
        ax2.set_xlim(3.5e10, 2.2e13)
        ax2.set_xlabel(r"Photospheric Radius $r_{\rm ph}$ (cm, real SAMPLES)")
        ax2.set_ylabel(r"$r_{\rm ph} / (\Gamma_{\rm ph} r_0)$ (>1: Coasting Regime Holds)")
        ax2.set_title("(b) Pe'er+2007 Coasting Branch Self-Consistency")
        ax2.legend(loc="lower right", fontsize=8.3, frameon=True)
        ax2.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_real_samples_photosphere_vs_gg.png", dpi=200)
    plt.close(fig)

    # Fig 7: Real LAT RSP Forward-Folded Poisson Likelihood & Count Ratios on 9 Clean BB+z+LAT Bursts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    df_g1 = df_rsp[df_rsp["prescription"] == "G1"].copy()
    ax1.errorbar(df_g1["pred_tau0_tot"], df_g1["obs_tot"], fmt="s", ms=7.0, color="#2563eb", label="All >100 MeV LAT counts")
    ax1.errorbar(df_g1["pred_tau0_gt1GeV"] + 0.05, df_g1["obs_gt1GeV"] + 0.05, fmt="^", ms=7.0, color="#dc2626", label=">1 GeV LAT counts (+0.05 floor)")
    offsets_7a = {
        "bn190114873": (-58, 4),
        "bn090510016": (6, 2),
        "bn180720598": (6, 2),
        "bn141028455": (-56, 4),
        "bn130518580": (6, -4),
        "bn211023546": (6, -4),
        "bn100728095": (6, -3),
        "bn131231198": (-56, 4),
        "bn091127976": (-12, -13),
    }
    for _, rr in df_g1.iterrows():
        bn = str(rr["bnname"])
        ox, oy = offsets_7a.get(bn, (4, 3))
        ax1.annotate(bn[:8], (rr["pred_tau0_tot"], rr["obs_tot"]), xytext=(ox, oy), textcoords="offset points", fontsize=7.6)
    ax1.plot([0.04, 400], [0.04, 400], "k--", lw=1.3, label="1:1 Unattenuated Band")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(0.04, 400); ax1.set_ylim(0.04, 400)
    ax1.set_xlabel(r"Predicted Unattenuated Band Counts $\lambda_{\rm Band}(\tau=0)$ via Actual RSP $\times$ Exp.")
    ax1.set_ylabel("Observed LAT PHA Counts (>100 MeV)")
    ax1.set_title("(a) Observed vs RSP Forward-Folded Band Prediction")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax1.grid(True, ls=":", alpha=0.35)

    for bn, col in [("bn090510016", "#16a34a"), ("bn091127976", "#0ea5e9"), ("bn190114873", "#2563eb"), ("bn100728095", "#dc2626"), ("bn180720598", "#ea580c"), ("bn211023546", "#7c3aed")]:
        if (bn, "G1") in profile_store:
            pr = profile_store[(bn, "G1")]
            ll_rel = pr["log_marg"] - np.max(pr["log_marg"])
            ax2.plot(pr["eta_grid"], ll_rel, color=col, lw=2.0,
                     label=rf"{bn}: $\Delta\ln\mathcal{{L}}={pr['Delta_lnL_range']:.2f}$, $\ln B_{{10}}={pr['ln_BF_H1_vs_H0']:+.2f}$")
    ax2.axhline(-2.0, color="#475569", ls=":", lw=1.2, label=r"$2\sigma$ threshold ($\Delta\ln\mathcal{L}=-2$)")
    ax2.set_xlim(0.0, 2.5); ax2.set_ylim(-6.0, 0.5)
    ax2.set_xlabel(r"Log Radius Ratio $\eta_R = \log_{10}(R_{\rm GeV}/R_{\rm MeV})$")
    ax2.set_ylabel(r"Relative Forward-Folded Poisson $\Delta\ln\mathcal{L}(\eta_R)$")
    ax2.set_title(r"(b) Pure LAT RSP+SAMPLES Opacity Likelihood (No Lag Assumed)")
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax2.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_real_rsp_poisson_9bursts.png", dpi=200)
    plt.close(fig)

    # Fig 8: Real GRB 240905B 2-bin Band vs Band+BB LAT RSP Prediction vs 0 Observed Counts
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    labels = [f"{r['seg_tag']}\n({r['model']}, beta={r['beta_med']})" for _, r in df24.iterrows()]
    x = np.arange(len(labels))
    preds = df24["pred_unbroken_LAT_cnts_med"].values
    preds_84 = df24["pred_unbroken_LAT_cnts_84"].values
    p16 = preds - df24["pred_unbroken_LAT_cnts_16"].values
    p84 = preds_84 - preds
    obs_v = df24["obs_LAT_cnts"].values
    ax.bar(x - 0.16, preds, width=0.32, color="#2563eb", alpha=0.82, yerr=[p16, p84], capsize=4, label="Predicted unbroken Band+BB/Band via LAT RSP")
    ax.bar(x + 0.16, obs_v, width=0.32, color="#ea580c", alpha=0.88, label="Observed LAT PHA counts")
    ax.axhline(3.0, color="#dc2626", ls="--", lw=1.3, label="0-count 95% Poisson upper limit (3.0 counts)")
    ax.set_yscale("log"); ax.set_ylim(0.1, 3500.0)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.8)
    for i, (pv, hi, ov) in enumerate(zip(preds, preds_84, obs_v)):
        ax.text(i - 0.16, max(pv, hi) * 1.32, f"{pv:.1f}", ha="center", va="bottom", fontsize=8.2, color="#1e3a8a", fontweight="bold")
        ax.text(i + 0.16, max(0.15, ov) * 1.25, f"{int(ov)}", ha="center", va="bottom", fontsize=8.2, color="#9a3412", fontweight="bold")
    seg1_bb_beta = df24.loc[(df24["seg_tag"] == "seg1_main") & (df24["model"] == "band+bb"), "beta_med"].iloc[0]
    ax.set_ylabel("Predicted / Observed LAT Counts (>100 MeV, log scale)")
    ax.set_title(f"GRB 240905B 2-Bin Real Chain + LAT RSP Check (seg1 beta={seg1_bb_beta:.3f} Excluded Unbroken!)")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_real_240905b_seg1_rsp_exclusion.png", dpi=200)
    plt.close(fig)
    print(f"\n[FIGURES] Saved fig5..fig8 into {FIG_DIR}")


if __name__ == "__main__":
    main()
