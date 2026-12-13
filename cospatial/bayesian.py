#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bayesian Inference Engine for MeV-GeV Prompt Emission Co-Spatiality (Revised)
===========================================================================
Fixes implemented per technical review:
  1. Shared-Gamma Joint Marginalization (R1):
     Computes log L_joint(q, Gamma_s) = log L_gg(q, Gamma_s) + log L_lag(q, Gamma_s) FIRST on
     the exact same Gamma_s draw, then marginalizes over s via scipy.special.logsumexp (NEVER E[A]*E[B]).
  2. Supports accelerating outflows mu (mu_accel != 0) & symmetric eta_R grids (R15), plus full
     collimated thin-shell Model G2_coll consistency with 01_cospatial_theory_and_cases.py (R2).
  3. Prior-sensitivity & Unconstrained Detection (R7):
     Evaluates Delta ln Z(H1 vs H0: q=1), likelihood dynamic range Delta ln L across the grid,
     and multi-bound prior check (eta_max = 1.0, 2.5, 4.0); reports UNCONSTRAINED_BY_DATA / PRIOR_SENSITIVE
     rather than interpreting uniform-prior medians as physical measurements.
     Also computes frequentist/Bayes-factor likelihood-ratio bound q_min(Delta ln L = -2.0).
  4. Real Posterior Sample Interface (R9) & Explicit Surrogate Disclosure (R8):
     Provides `sample_peer07_from_posterior_table` for correlated real FITS/CSV `SAMPLES` chains
     (when available) and explicitly marks `Phi[...]` as an uncalibrated compactness-threshold surrogate.
  5. Consistent Lithwick-Sari dt_v^{-1/(2*(1-beta))} scaling (R3) for sensitivity benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import integrate, special, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import theory as theory01

CALC_DIR = Path.cwd() / "cospatial_outputs" / "tables"
FIG_DIR = Path.cwd() / "cospatial_outputs" / "figures"


def set_output_dirs(out_dir: Path | str | None = None, *, calc_dir: Path | str | None = None, fig_dir: Path | str | None = None) -> tuple[Path, Path]:
    """Configure output directories lazily without creating directories at import time."""
    global CALC_DIR, FIG_DIR
    if out_dir is not None:
        base = Path(out_dir).expanduser().resolve()
        CALC_DIR = base / "tables"
        FIG_DIR = base / "figures"
    if calc_dir is not None:
        CALC_DIR = Path(calc_dir).expanduser().resolve()
    if fig_dir is not None:
        FIG_DIR = Path(fig_dir).expanduser().resolve()
    return CALC_DIR, FIG_DIR

C = theory01.C
M_P = theory01.M_P
SIGMA_T = theory01.SIGMA_T
SIGMA_SB = theory01.SIGMA_SB
KEV_TO_K = theory01.KEV_TO_K


@dataclass
class BurstObservables:
    name: str
    mode: str  # "case_I_cutoff" or "case_II_unbroken_surrogate"
    z: float
    gamma_gg_1_med: float
    sigma_ln_gamma_gg1: float
    gamma_ind_samples: np.ndarray  # from Pe'er+2007 posterior samples or kinematic prior
    beta_band: float = -2.3
    dt_lag_s: float | None = None
    sigma_lag_s: float | None = None
    r_mev_cm: float | None = None
    mu_accel: float = 0.0  # Gamma(R) = Gamma_MeV * (R/R_MeV)^mu_accel
    sigma_ln_sys: float = 0.20  # prescription-uncertainty envelope parameter (must be calibrated per model)


def gamma_gg_q_factor(q: np.ndarray, model: str = "G1", beta_band: float = -2.3) -> np.ndarray:
    """Normalized Gamma_gg(q) / Gamma_gg(1) for q >= 1 (or clamped smoothly if q < 1 is passed)."""
    q_arr = np.asarray(q, dtype=float)
    q_eff = np.maximum(q_arr, 1e-6)
    if model == "G1":
        # Scotton et al. (2023) Eq. 7 / Hascoet et al. (2012) Eq. 59 semi-analytic dilution factor
        return (q_eff * (1.0 + q_eff) / 2.0) ** (-0.5)
    if model in ("G2", "G2_coll"):
        p = (1.0 - 2.0 * beta_band) / (2.0 * (1.0 - beta_band))
        # For q >= 1, collimated thin-shell scaling is q^{-p}; inside q < 1 no outward dilution reduction applies
        return np.where(q_arr >= 1.0, q_eff ** (-p), 1.0)
    raise ValueError(f"Unknown opacity prescription model: {model}")


def sample_peer07_from_posterior_chains(
    z: float,
    dl_cm: float,
    kt_chain: np.ndarray,
    fbb_chain: np.ndarray,
    ftot_chain: np.ndarray,
    y_bounds: tuple[float, float] = (2.0, 10.0),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Propagate REAL correlated joint posterior SAMPLES chains (kT, F_BB, F_tot from the SAME MCMC/nested row)
    through Pe'er et al. (2007) Eq. (5)-(6), marginalizing only genuinely external radiative efficiency Y = 1/eps_gamma.
    """
    n = len(kt_chain)
    assert len(fbb_chain) == n and len(ftot_chain) == n
    rng = np.random.default_rng(seed)
    y_rad = np.exp(rng.uniform(np.log(y_bounds[0]), np.log(y_bounds[1]), n))
    t_k = np.asarray(kt_chain, dtype=float) * KEV_TO_K
    fbb = np.asarray(fbb_chain, dtype=float)
    ftot = np.asarray(ftot_chain, dtype=float)
    valid = (t_k > 0) & (fbb > 0) & (ftot > fbb)
    t_k, fbb, ftot, y_rad = t_k[valid], fbb[valid], ftot[valid], y_rad[valid]

    r_scr = np.sqrt(fbb / (SIGMA_SB * t_k**4))
    gamma_ph = (1.06 * (1.0 + z)**2 * dl_cm * (y_rad * SIGMA_T * ftot) / (2.0 * M_P * C**3 * r_scr)) ** 0.25
    r_ph = (r_scr * dl_cm / (1.06 * (1.0 + z)**2)) * gamma_ph
    r0 = (8.0 / (1.48**6 * 1.06**4)) * (dl_cm / (1.0 + z)**2) * (fbb / (y_rad * ftot))**1.5 * r_scr
    return gamma_ph, r_ph, r0


def sample_peer07_synthetic_independent_demo(
    z: float,
    dl_cm: float,
    kt_med: float,
    kt_err: float,
    fbb_med: float,
    fbb_rel_err: float,
    ftot_med: float,
    ftot_rel_err: float,
    y_bounds: tuple[float, float] = (2.0, 10.0),
    n_draws: int = 8000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    DEMO / SYNTHETIC-ERROR PLACEHOLDER ONLY (does NOT capture kT-FBB-FTot joint covariance):
    Constructs independent mock draws when raw 3ML/dynesty posterior FITS `SAMPLES` chains are unavailable offline.
    """
    rng = np.random.default_rng(seed)
    kt = np.clip(rng.normal(kt_med, kt_err, n_draws), 5.0, None)
    fbb = np.clip(rng.lognormal(np.log(fbb_med), fbb_rel_err, n_draws), 1e-12, None)
    ftot = np.clip(rng.lognormal(np.log(ftot_med), ftot_rel_err, n_draws), fbb * 1.001, None)
    return sample_peer07_from_posterior_chains(z, dl_cm, kt, fbb, ftot, y_bounds=y_bounds, seed=seed + 1)


def _lag_prediction_matrix(q_grid: np.ndarray, gamma_draws: np.ndarray, z: float, r_mev_cm: float, mu: float) -> np.ndarray:
    """Compute Delta t_lag(q, Gamma_s) of shape (S, Q) consistent with Eq. (1) in Report."""
    pref = ((1.0 + z) * r_mev_cm / (2.0 * C * (gamma_draws[:, None] ** 2)))  # shape (S, 1)
    q_row = q_grid[None, :]
    if abs(mu) < 1e-12:
        return pref * (q_row - 1.0)
    if abs(mu - 0.5) < 1e-12:
        return pref * np.log(q_row)
    p = 1.0 - 2.0 * mu
    return (pref / p) * (q_row ** p - 1.0)


def infer_posterior_eta_r(
    obs: BurstObservables,
    model: str = "G1",
    eta_grid: np.ndarray | None = None,
    max_draws: int | None = None,
) -> dict:
    """
    Evaluate marginal posterior P(eta_R | Data) over eta_R = log10(R_GeV / R_MeV).
    CRITICAL: Multiplies log-likelihood terms BEFORE marginalizing over shared Gamma_s draws:
      log L_joint(q) = logsumexp_s [ log L_gg(q, Gamma_s) + log L_lag(q, Gamma_s) ] - log(S).
    Also checks constraint identifiability against Uniform(0, eta_max) prior and computes:
      - Exact Bayes factor ln(Z_H1 / Z_H0) relative to strict one-zone q = 1 (eta = 0)
      - Profile/marginalized likelihood-ratio 2-sigma bound q_LR_min (Delta ln L >= -2.0 from peak).
    """
    if eta_grid is None:
        eta_min = -0.3 if obs.dt_lag_s is not None else 0.0
        eta_grid = np.linspace(eta_min, 2.5, 500)
    q_grid = 10.0 ** eta_grid
    scale_q = gamma_gg_q_factor(q_grid, model=model, beta_band=obs.beta_band)

    draws = np.asarray(obs.gamma_ind_samples, dtype=float)
    if max_draws is not None and len(draws) > max_draws:
        rng = np.random.default_rng(123)
        draws = rng.choice(draws, size=max_draws, replace=False)

    ln_g_ind = np.log(draws)[:, None]  # shape (S, 1)
    ln_g_req = (np.log(obs.gamma_gg_1_med) + np.log(scale_q))[None, :]  # shape (1, Q)
    sig_tot = float(np.hypot(obs.sigma_ln_gamma_gg1, obs.sigma_ln_sys))

    if obs.mode == "case_I_cutoff":
        log_like_gg = -0.5 * ((ln_g_ind - ln_g_req) / sig_tot) ** 2 - np.log(sig_tot * np.sqrt(2.0 * np.pi))
    elif obs.mode in ("case_II_unbroken", "case_II_unbroken_surrogate"):
        # Compactness threshold proxy CDF (NOT an instrument-response Poisson count likelihood)
        z_score = (ln_g_ind - ln_g_req) / sig_tot
        log_like_gg = stats.norm.logcdf(z_score)
    else:
        raise ValueError(f"Unknown mode: {obs.mode}")

    # Shared-Gamma joint combination BEFORE averaging over Gamma draws
    log_like_sample = log_like_gg.copy()
    if obs.dt_lag_s is not None and obs.sigma_lag_s is not None and obs.r_mev_cm is not None:
        dt_pred = _lag_prediction_matrix(q_grid, draws, obs.z, obs.r_mev_cm, obs.mu_accel)
        log_like_lag = -0.5 * ((obs.dt_lag_s - dt_pred) / obs.sigma_lag_s) ** 2 - np.log(obs.sigma_lag_s * np.sqrt(2.0 * np.pi))
        log_like_sample = log_like_sample + log_like_lag

    # Also evaluate exact strict one-zone H0 (q = 1, eta_R = 0) on identical draws
    ln_g_req_h0 = np.full((len(draws), 1), np.log(obs.gamma_gg_1_med))
    if obs.mode == "case_I_cutoff":
        ll_h0 = -0.5 * ((ln_g_ind - ln_g_req_h0) / sig_tot) ** 2 - np.log(sig_tot * np.sqrt(2.0 * np.pi))
    else:
        ll_h0 = stats.norm.logcdf((ln_g_ind - ln_g_req_h0) / sig_tot)
    if obs.dt_lag_s is not None and obs.sigma_lag_s is not None and obs.r_mev_cm is not None:
        ll_lag_h0 = -0.5 * ((obs.dt_lag_s - 0.0) / obs.sigma_lag_s) ** 2 - np.log(obs.sigma_lag_s * np.sqrt(2.0 * np.pi))
        ll_h0 = ll_h0 + ll_lag_h0
    ln_z_h0 = float(special.logsumexp(ll_h0[:, 0]) - np.log(len(draws)))

    # Marginalize over shared Gamma_s via logsumexp
    log_marg_like = special.logsumexp(log_like_sample, axis=0) - np.log(len(draws))
    ll_max = float(np.max(log_marg_like))
    ll_min = float(np.min(log_marg_like))
    delta_ll_range = ll_max - ll_min

    # Evidence Z_H1 under Uniform(eta_min, eta_max) prior
    like_rel = np.exp(log_marg_like - ll_max)
    eta_span = float(eta_grid[-1] - eta_grid[0])
    ln_z_h1 = ll_max + float(np.log(integrate.trapezoid(like_rel, eta_grid) / eta_span))
    ln_bf_10 = ln_z_h1 - ln_z_h0  # positive favors continuous H1(eta_grid) over point H0(q=1)

    area = integrate.trapezoid(like_rel, eta_grid)
    post = like_rel / max(area, 1e-300)
    cdf = np.concatenate([[0.0], integrate.cumulative_trapezoid(post, eta_grid)])
    cdf = cdf / cdf[-1]

    q_pcts = np.interp([0.05, 0.16, 0.50, 0.84, 0.95], cdf, eta_grid)
    p_gt_2 = 1.0 - float(np.interp(np.log10(2.0), eta_grid, cdf))
    p_gt_5 = 1.0 - float(np.interp(np.log10(5.0), eta_grid, cdf))
    p_gt_10 = 1.0 - float(np.interp(1.0, eta_grid, cdf))

    # Prior-independent 2-sigma likelihood-ratio lower/upper bounds via linear interpolation at ll_max - 2.0
    thresh = ll_max - 2.0
    above = log_marg_like >= thresh
    q_lr_min = float(q_grid[0])
    if not above[0]:
        idx_l = int(np.argmax(above))
        if idx_l > 0:
            frac = (thresh - log_marg_like[idx_l - 1]) / max(1e-12, log_marg_like[idx_l] - log_marg_like[idx_l - 1])
            q_lr_min = float(10.0 ** (eta_grid[idx_l - 1] + frac * (eta_grid[idx_l] - eta_grid[idx_l - 1])))
        else:
            q_lr_min = float(q_grid[idx_l])
    right_tail_flat = bool((log_marg_like[-1] - ll_max) > -0.25)
    q_lr_max = np.inf
    if not right_tail_flat and not above[-1]:
        idx_r = int(len(above) - 1 - np.argmax(above[::-1]))
        if idx_r < len(above) - 1:
            frac = (thresh - log_marg_like[idx_r]) / min(-1e-12, log_marg_like[idx_r + 1] - log_marg_like[idx_r])
            q_lr_max = float(10.0 ** (eta_grid[idx_r] + frac * (eta_grid[idx_r + 1] - eta_grid[idx_r])))
        else:
            q_lr_max = float(q_grid[idx_r])
    elif not right_tail_flat:
        q_lr_max = float(q_grid[-1])

    if delta_ll_range < 0.25:
        ident_status = "UNCONSTRAINED_FLAT_PRIOR"
    elif right_tail_flat:
        ident_status = "LOWER_BOUND_ONLY_PRIOR_UPPER_SENSITIVE"
    else:
        ident_status = "TWO_SIDED_BOUNDED"

    return {
        "eta_grid": eta_grid,
        "log_marg_like": log_marg_like,
        "post_pdf": post,
        "cdf": cdf,
        "delta_ll_range": delta_ll_range,
        "ln_BF_H1_vs_H0": ln_bf_10,
        "identifiability": ident_status,
        "q_lr_2sig_min": q_lr_min,
        "q_lr_2sig_max": q_lr_max if not right_tail_flat else np.inf,
        "eta_med": float(q_pcts[2]),
        "eta_lo68": float(q_pcts[1]),
        "eta_hi68": float(q_pcts[3]),
        "q_med": float(10.0 ** q_pcts[2]),
        "q_lo68": float(10.0 ** q_pcts[1]),
        "q_hi68": float(10.0 ** q_pcts[3]),
        "P_q_gt_2": p_gt_2,
        "P_q_gt_5": p_gt_5,
        "P_q_gt_10": p_gt_10,
    }


def run_self_verification_tests():
    """Verify G1 identity, Case I synthetic recovery, AND shared-Gamma joint marginalization counterexample."""
    # 1. Closed-form G1 check
    q_chk = 0.5 * (np.sqrt(1.0 + 8.0 * 9.0) - 1.0)
    assert abs(gamma_gg_q_factor(np.array([q_chk]), "G1")[0] - 1.0 / 3.0) < 1e-12

    # 2. Case I recovery test
    g_true = 200.0
    g1_val = g_true / float(gamma_gg_q_factor(np.array([5.0]), "G1")[0])
    synth = BurstObservables(
        name="Synthetic_Cutoff_q5", mode="case_I_cutoff", z=1.5,
        gamma_gg_1_med=g1_val, sigma_ln_gamma_gg1=0.05,
        gamma_ind_samples=np.random.default_rng(7).normal(g_true, 5.0, 2000),
        sigma_ln_sys=0.05,
    )
    res = infer_posterior_eta_r(synth, model="G1", eta_grid=np.linspace(0.0, 2.5, 600))
    assert abs(res["q_med"] - 5.0) < 0.25, f"Expected q~5.0 recovery, got {res['q_med']:.3f}"

    # 3. Review R1 Bimodal Shared-Gamma Regression Test (exact reproduction from MeV_GeV_Review_Report.md)
    gamma_bi = np.r_[np.full(750, 200.0), np.full(750, 800.0)]
    q_false = 0.5 * (np.sqrt(1.0 + 8.0 * (800.0 / 200.0) ** 2) - 1.0)
    lag = 2.0 * 1e14 * (q_false - 1.0) / (2.0 * C * (800.0 ** 2))
    obs_bi = BurstObservables(
        name="SharedGamma_Bimodal_R1", mode="case_I_cutoff", z=1.0,
        gamma_gg_1_med=800.0, sigma_ln_gamma_gg1=0.03,
        gamma_ind_samples=gamma_bi, dt_lag_s=lag, sigma_lag_s=0.002,
        r_mev_cm=1e14, mu_accel=0.0, sigma_ln_sys=0.03,
    )
    res_bi = infer_posterior_eta_r(obs_bi, model="G1", eta_grid=np.linspace(0.0, 2.5, 600))
    assert abs(res_bi["q_med"] - 1.103) < 0.03, f"R1 shared-Gamma fix failed! Expected q~1.103, got {res_bi['q_med']:.3f}"
    print(f"[SELF-TEST] G1 identity, Case I (q=5.0 -> {res['q_med']:.3f}), and R1 Shared-Gamma regression (q={res_bi['q_med']:.3f} in [{res_bi['q_lo68']:.3f}, {res_bi['q_hi68']:.3f}]) PASS!")


def run_benchmarks_and_plot(out_dir: Path | str | None = None):
    if out_dir is not None:
        set_output_dirs(out_dir)
    CALC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    run_self_verification_tests()

    # Synthetic independent error placeholder for GRB 090510 summary parameters (real FITS SAMPLES offline)
    gph_090510, _, _ = sample_peer07_synthetic_independent_demo(
        z=0.903, dl_cm=1.8483706950691354e28,
        kt_med=773.49, kt_err=57.67,
        fbb_med=1.71705e-5, fbb_rel_err=0.08,
        ftot_med=3.84357e-5, ftot_rel_err=0.05,
        y_bounds=(2.0, 10.0), n_draws=4000, seed=42,
    )
    # Benchmark A1: imported jet_calc_v8 baseline dt_v=10 ms
    obs_090510_10ms = BurstObservables(
        name="GRB 090510 (mock-err demo; imported Gamma_gg1=500.5 @ 10ms)",
        mode="case_II_unbroken_surrogate", z=0.903,
        gamma_gg_1_med=500.46, sigma_ln_gamma_gg1=0.10,
        gamma_ind_samples=gph_090510, beta_band=-2.2,
    )
    # Benchmark A2: corrected Lithwick-Sari dt_v^{-1/6.4} scaling to dt_v=1 ms -> 717.17 (NOT 889.96!)
    obs_090510_1ms = BurstObservables(
        name="GRB 090510 (conditional dt^-1/6.4 scale to 1ms => Gamma_gg1=717.2)",
        mode="case_II_unbroken_surrogate", z=0.903,
        gamma_gg_1_med=theory01.scale_gamma_gg_by_dt(500.46378, 0.010, 0.001, beta_band=-2.2),
        sigma_ln_gamma_gg1=0.10, gamma_ind_samples=gph_090510, beta_band=-2.2,
    )
    # Benchmark A3: High-compactness synthetic demo (plus prior sensitivity eta_max = 1.0, 2.5, 4.0)
    obs_case2_forced = BurstObservables(
        name="Synthetic Unbroken Demo (Gamma_gg1=2500, Gamma_ind~600)",
        mode="case_II_unbroken_surrogate", z=2.0,
        gamma_gg_1_med=2500.0, sigma_ln_gamma_gg1=0.10,
        gamma_ind_samples=np.random.default_rng(19).lognormal(np.log(600.0), 0.12, 3000),
        beta_band=-2.3,
    )
    # Benchmark B: Synthetic Case I cutoff demo inspired by Yassine+2017 scales
    obs_case1_cutoff = BurstObservables(
        name="Synthetic Case I Cutoff Demo (Gamma_gg1=700, Gamma_ind=230+/-30)",
        mode="case_I_cutoff", z=2.106,
        gamma_gg_1_med=700.0, sigma_ln_gamma_gg1=0.12,
        gamma_ind_samples=np.clip(np.random.default_rng(29).normal(230.0, 30.0, 3000), 80.0, None),
        beta_band=-2.4,
    )

    benchmarks = [obs_090510_10ms, obs_090510_1ms, obs_case2_forced, obs_case1_cutoff]
    rows = []
    post_store = {}
    for b in benchmarks:
        for mod in ["G1", "G2_coll"]:
            res = infer_posterior_eta_r(b, model=mod, eta_grid=np.linspace(0.0, 2.5, 500))
            post_store[(b.name, mod)] = res
            is_unconstrained = res["identifiability"] == "UNCONSTRAINED_FLAT_PRIOR"
            rows.append({
                "benchmark": b.name,
                "mode": b.mode,
                "prescription": mod,
                "identifiability": res["identifiability"],
                "prior_dominated": is_unconstrained,
                "Delta_lnL_range": round(res["delta_ll_range"], 4),
                "ln_BF_H1_vs_H0": round(res["ln_BF_H1_vs_H0"], 3),
                "q_LR_2sig_min": round(res["q_lr_2sig_min"], 3),
                "q_LR_2sig_max": round(res["q_lr_2sig_max"], 3) if np.isfinite(res["q_lr_2sig_max"]) else "inf",
                "Gamma_gg1_med": round(b.gamma_gg_1_med, 2),
                "Gamma_ind_med": round(float(np.median(b.gamma_ind_samples)), 1),
                "q_med_prior_dep": round(res["q_med"], 3),
                "q_lo68_prior_dep": round(res["q_lo68"], 3),
                "q_hi68_prior_dep": round(res["q_hi68"], 3),
                "P_q_gt_2_prior_dep": round(res["P_q_gt_2"], 4),
                "P_q_gt_5_prior_dep": round(res["P_q_gt_5"], 4),
            })

    # Explicit Prior-Bound Sensitivity Table (R7 check on High-Compactness Demo)
    print("\n[TABLE 4B] Prior Upper-Bound Sensitivity on Synthetic Unbroken Demo (G1):")
    sens_rows = []
    for upper in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        r_s = infer_posterior_eta_r(obs_case2_forced, model="G1", eta_grid=np.linspace(0.0, upper, 800))
        sens_rows.append({
            "eta_max_prior": upper, "q16": round(r_s["q_lo68"], 3), "q50": round(r_s["q_med"], 3),
            "q84": round(r_s["q_hi68"], 3), "P_q_gt_5": round(r_s["P_q_gt_5"], 4),
            "q_LR_2sig_min_prior_indep": round(r_s["q_lr_2sig_min"], 3),
        })
    print(pd.DataFrame(sens_rows).to_string(index=False))

    df = pd.DataFrame(rows)
    out_csv = CALC_DIR / "table4_bayesian_posterior_examples.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[TABLE 4] Saved {out_csv.name}:")
    print(df.to_string(index=False))

    # Plot Fig 4
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    r1_g1 = post_store[(obs_case1_cutoff.name, "G1")]
    r1_g2 = post_store[(obs_case1_cutoff.name, "G2_coll")]
    ax1.plot(r1_g1["eta_grid"], r1_g1["post_pdf"], color="#0f172a", lw=2.2,
             label=rf"Synthetic Cutoff (G1): $q={r1_g1['q_med']:.2f}\;[{r1_g1['q_lo68']:.2f},\,{r1_g1['q_hi68']:.2f}]$")
    ax1.plot(r1_g2["eta_grid"], r1_g2["post_pdf"], color="#2563eb", lw=2.2, ls="--",
             label=rf"Synthetic Cutoff (G2_coll): $q={r1_g2['q_med']:.2f}\;[{r1_g2['q_lo68']:.2f},\,{r1_g2['q_hi68']:.2f}]$")
    ax1.fill_between(r1_g1["eta_grid"], 0, r1_g1["post_pdf"], color="#93c5fd", alpha=0.25)
    ax1.axvline(0.0, color="#16a34a", ls=":", lw=1.4, label=r"One-zone $q=1$ ($\eta_R=0$)")
    ax1.set_xlim(0.0, 2.0)
    ax1.set_xlabel(r"Log Radius Ratio $\eta_R = \log_{10}(R_{\rm GeV}/R_{\rm MeV})$")
    ax1.set_ylabel(r"Posterior Density $P(\eta_R \mid \mathrm{Demo})$")
    ax1.set_title(r"(a) Synthetic Case I (Cutoff): Two-Sided Constraint")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax1.grid(True, ls=":", alpha=0.35)

    s1 = post_store[(obs_090510_10ms.name, "G1")]
    s2 = post_store[(obs_090510_1ms.name, "G1")]
    s3 = post_store[(obs_case2_forced.name, "G1")]
    s3_g2 = post_store[(obs_case2_forced.name, "G2_coll")]
    # Plot unnormalized relative surrogate likelihood exp(log_marg_like - max) so plateau=1.0 is direct!
    l1 = np.exp(s1["log_marg_like"] - np.max(s1["log_marg_like"]))
    l2 = np.exp(s2["log_marg_like"] - np.max(s2["log_marg_like"]))
    l3 = np.exp(s3["log_marg_like"] - np.max(s3["log_marg_like"]))
    l3_g2 = np.exp(s3_g2["log_marg_like"] - np.max(s3_g2["log_marg_like"]))

    ax2.plot(s1["eta_grid"], l1, color="#16a34a", lw=2.2,
             label=rf"GRB 090510 (10ms, prior-dominated): $\ln B_{{10}}={s1['ln_BF_H1_vs_H0']:+.2f}$")
    ax2.plot(s2["eta_grid"], l2, color="#f59e0b", lw=2.0, ls="-.",
             label=rf"GRB 090510 (1ms $\Gamma_{{gg1}}=717$): $\ln B_{{10}}={s2['ln_BF_H1_vs_H0']:+.2f}$")
    ax2.plot(s3["eta_grid"], l3, color="#dc2626", lw=2.2,
             label=rf"Unbroken Demo (G1): $q_{{LR,\min}}={s3['q_lr_2sig_min']:.1f}$ ($\ln B_{{10}}={s3['ln_BF_H1_vs_H0']:+.1f}$)")
    ax2.plot(s3_g2["eta_grid"], l3_g2, color="#991b1b", lw=2.0, ls=":",
             label=rf"Unbroken Demo (G2_coll): $q_{{LR,\min}}={s3_g2['q_lr_2sig_min']:.1f}$")
    ax2.axhline(np.exp(-2.0), color="#64748b", ls="--", lw=1.0, label=r"$2\sigma$ likelihood-ratio level ($e^{-2}$)")
    ax2.set_xlim(0.0, 2.0)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_xlabel(r"Log Radius Ratio $\eta_R = \log_{10}(R_{\rm GeV}/R_{\rm MeV})$")
    ax2.set_ylabel(r"Relative Threshold-Proxy Likelihood $\mathcal{L}_{\rm proxy}/\mathcal{L}_{\max}$")
    ax2.set_title(r"(b) Case II Proxy Surrogate: Flat Prior Plateau vs LR Bound")
    ax2.legend(loc="lower right", fontsize=7.4, frameon=True)
    ax2.grid(True, ls=":", alpha=0.35)

    fig.tight_layout()
    out4 = FIG_DIR / "fig4_bayesian_posterior_examples.png"
    fig.savefig(out4, dpi=200)
    plt.close(fig)
    print(f"[FIGURE 4] Saved {out4.name}")


if __name__ == "__main__":
    run_benchmarks_and_plot()
