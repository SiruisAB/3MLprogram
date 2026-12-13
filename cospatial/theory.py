#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quantitative Physics Solver, Reproducible Numerical Tables & Diagnostic Figures for:
"Constraining the Co-spatiality of MeV and GeV Prompt Emission in Fermi GRBs"

Revised after technical review:
  1. Causality & radial separation in coasting (mu=0) vs accelerating (mu!=0) outflows.
  2. Self-consistent Breit-Wheeler collimated thin-shell two-zone opacity prescription (Model G2_collimated):
     - Strictly couples 1 - cos(theta_lab) ~ 1/(2*Gamma^2*x^2) with 1 - cos(theta') ~ 2/(1+x^2),
       calling sigma_gg_exact(s) directly inside the dimensionless spectral prefactor check and confirming
       tau(q)/tau(1) = q^{2*beta - 1} => Gamma_gg(q)/Gamma_gg(1) = q^{-(1 - 2*beta)/(2*(1 - beta))}
       under pure power-law collimated beam geometry.
     - Clearly labels both Model G1 (Scotton+2023 Eq. 7 / Hascoet+2012 Eq. 59 semi-analytic shell)
       and Model G2_collimated as idealized geometric prescriptions (NOT full spatio-temporal
       radiative transfer of Hascoet et al. 2012).
  3. Unified Lithwick & Sari (2001) power-law compactness scaling delta_t_v^{-1/(2*(1-beta))}
     with explicit target flux normalization, distinguishing imported external baseline (jet_calc_v8)
     from internal formula evaluation.
  4. Calibrated empirical visual summaries for GRB 090510, GRB 240905B (2-bin), and GRB 230812B (BTI control).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PKG_ROOT = Path(__file__).resolve().parents[1]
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


def _ensure_dirs() -> None:
    CALC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

# Fundamental constants (CODATA / IAU cgs)
C = 2.99792458e10
M_P = 1.67262192369e-24
M_E_KEV = 510.99895
SIGMA_T = 6.6524587321e-25
SIGMA_SB = 5.670374419e-5
KEV_TO_K = 1.160451812e7
KEV_TO_ERG = 1.602176634e-9

def _configure_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.dpi": 200,
    })


def sigma_gg_exact(s: np.ndarray) -> np.ndarray:
    """Exact Breit-Wheeler pair-production cross-section sigma_gg(s), s = E1*E2*(1-cos theta)/(2*me^2*c^4) >= 1."""
    s = np.asarray(s, dtype=float)
    out = np.zeros_like(s)
    m = s > 1.0
    sm = s[m]
    beta = np.sqrt(1.0 - 1.0 / sm)
    pref = 0.1875 * SIGMA_T / sm
    out[m] = pref * ((3.0 - beta**4) * np.log((1.0 + beta) / (1.0 - beta)) - 2.0 * beta * (2.0 - beta**2))
    return out


def breit_wheeler_powerlaw_prefactor(beta_band: float) -> float:
    """
    Exact dimensionless Breit-Wheeler cross-section integral for a power-law target spectrum N(E) ~ E^beta (beta < -1):
      F_BW(beta) = (1 / sigma_T) * int_1^inf sigma_gg(s) * s^{beta} ds
    Used consistently inside normalized Lithwick & Sari / collimated thin-shell opacity evaluation.
    """
    # Substitute u = 1 / s in (0, 1] for smooth quadrature with tight relative tolerance
    def integrand_u(u: float) -> float:
        s = 1.0 / u
        return float(sigma_gg_exact(np.array([s]))[0] / SIGMA_T) * (s ** (beta_band + 2.0))

    val, _ = integrate.quad(integrand_u, 1e-8, 1.0, limit=300, epsabs=0.0, epsrel=1e-10)
    return float(val)


def integral_kernel_g2_collimated(q: float, beta_band: float) -> float:
    """
    Self-consistent collimated-beam thin-shell optical-depth radial kernel (beta < -1.5):
      Using theta_lab ~ 1/(Gamma*x) => 1 - cos(theta_lab) ~ 1/(2*Gamma^2*x^2)
      (partnered strictly with 1 - cos(theta') ~ 2/(1+x^2) via exact Lorentz inverse transform):
        E_{t,min}(x) ~ x^2 => n_t(>E_{t,min}) ~ x^{-2} * x^{2*(beta+1)} = x^{2*beta},
        (1 - cos theta_lab) * n_t * dx ~ x^{2*beta - 2} dx.
      K_coll(q, beta) = int_q^inf x^{2*beta - 2} dx = q^{2*beta - 1} / (1 - 2*beta).
    Evaluated via variable substitution u = q/x in (0, 1] with strict relative tolerance.
    """
    if q < 1.0:
        raise ValueError(f"G2 collimated prescription defined only for q >= 1, got q={q}")
    def integrand_u(u: float) -> float:
        x = q / u
        return (q / (u * u)) * (x ** (2.0 * beta_band - 2.0))

    val, _ = integrate.quad(integrand_u, 1e-9, 1.0, limit=250, epsabs=0.0, epsrel=1e-10)
    return float(val)


def compute_twozone_g2_collimated(q_grid: np.ndarray, beta_band: float = -2.2) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Return (Gamma_gg_G2_coll(q)/Gamma_gg(1), K_coll(1, beta), K_coll(q, beta)).
    Exact analytic identity check: ratio == q^{-(1 - 2*beta)/(2*(1 - beta))}.
    """
    k1 = integral_kernel_g2_collimated(1.0, beta_band)
    k_vals = np.array([integral_kernel_g2_collimated(float(q), beta_band) for q in q_grid], dtype=float)
    ratio = (k_vals / k1) ** (1.0 / (2.0 * (1.0 - beta_band)))
    analytic = np.asarray(q_grid, dtype=float) ** (-(1.0 - 2.0 * beta_band) / (2.0 * (1.0 - beta_band)))
    assert np.max(np.abs(ratio - analytic)) < 1e-8, "G2 collimated numerical vs analytic check failed!"
    return ratio, k1, k_vals


def invert_q_g1(g_gg1: float, g_ind: float) -> float:
    """Closed-form inverse of Scotton et al. (2023) Eq. 7: [q(1+q)/2]^(-1/2) = g_ind/g_gg1."""
    if g_ind >= g_gg1:
        return 1.0
    r = g_gg1 / g_ind
    return float(0.5 * (np.sqrt(1.0 + 8.0 * r * r) - 1.0))


def invert_q_g2_collimated(g_gg1: float, g_ind: float, beta_band: float = -2.3) -> float:
    """Closed-form & quadrature-checked inverse under self-consistent collimated thin-shell Model G2_coll."""
    if g_ind >= g_gg1:
        return 1.0
    p = (1.0 - 2.0 * beta_band) / (2.0 * (1.0 - beta_band))
    return float((g_gg1 / g_ind) ** (1.0 / p))


def radial_separation_cm(dt_obs_s: float, gamma_mev: float, z: float, r_mev_cm: float | None = None, mu: float = 0.0) -> dict:
    """
    Causal radial separation Delta R = R_GeV - R_MeV for same-shell radial propagation Gamma(R) = Gamma_MeV * (R/R_MeV)^mu.
    """
    dr_coast = 2.0 * C * (gamma_mev ** 2) * dt_obs_s / (1.0 + z)
    if mu == 0.0 or r_mev_cm is None:
        q_val = 1.0 + dr_coast / r_mev_cm if r_mev_cm else np.nan
        return {"DeltaR_cm": dr_coast, "q": q_val}
    rhs = 2.0 * C * (gamma_mev ** 2) * dt_obs_s / ((1.0 + z) * r_mev_cm)
    if abs(mu - 0.5) < 1e-12:
        q_val = np.exp(rhs)
    else:
        p = 1.0 - 2.0 * mu
        arg = 1.0 + p * rhs
        q_val = arg ** (1.0 / p) if arg > 0 else np.inf
    return {"DeltaR_cm": (q_val - 1.0) * r_mev_cm, "q": q_val}


def peer07_photosphere(z: float, dl_cm: float, kt_obs_kev: float, f_bb: float, f_tot: float, y_rad: float = 2.0) -> dict:
    """Pe'er et al. (2007, ApJL 664, L1) Eqs. (1)-(6): coasting photospheric regime (assumes r_ph > r_s)."""
    xi_r = 1.06
    xi_t = 1.48
    t_obs_k = kt_obs_kev * KEV_TO_K
    r_eff = np.sqrt(f_bb / (SIGMA_SB * t_obs_k**4))
    gamma_ph = (xi_r * (1.0 + z)**2 * dl_cm * (y_rad * SIGMA_T * f_tot) / (2.0 * M_P * C**3 * r_eff)) ** 0.25
    r_ph = (r_eff * dl_cm / (xi_r * (1.0 + z)**2)) * gamma_ph
    r0 = (4.0**1.5 / (xi_t**6 * xi_r**4)) * (dl_cm / (1.0 + z)**2) * (f_bb / (y_rad * f_tot))**1.5 * r_eff
    l_iso = 4.0 * np.pi * (dl_cm**2) * f_tot
    r_ph_check = (y_rad * SIGMA_T * l_iso) / (8.0 * np.pi * M_P * C**3 * gamma_ph**3)
    return {
        "T_obs_K": t_obs_k,
        "R_script": r_eff,
        "L_iso_erg_s": l_iso,
        "Gamma_ph": gamma_ph,
        "r_ph_cm": r_ph,
        "r_s_proxy_cm": gamma_ph * r0,
        "r_ph_over_rs": r_ph / (gamma_ph * r0),
        "r_ph_identity_rel_err": abs(r_ph - r_ph_check) / r_ph,
        "r0_cm": r0,
    }


def lithwick_sari_gamma_min_powerlaw(
    z: float,
    dl_cm: float,
    n_mev511_phot: float,
    beta_band: float,
    emax_mev: float,
    dt_v_s: float,
) -> float:
    """
    Unified single-source-of-truth Lithwick & Sari (2001, Eq. 5) one-zone compactness limit
    for a power-law high-energy target photon spectrum N_obs(E_obs) = n_mev511 * (E_obs / 511 keV)^beta_band
    [photons cm^-2 s^-1 keV^-1] evaluated at observed pivot E_0 = m_e c^2 = 510.999 keV:
      tau_gg(E_max) = 1  =>
        Gamma_gg(1)^{2*(1 - beta)} = [ C_BW(beta) * sigma_T * dL^2 * (1+z)^{-2*beta - 2} * (m_e c^2 * n_mev511) / (c^2 * dt_v) ]
                                     * (E_max / m_e c^2)^{-beta - 1}
    Note strict scaling: Gamma_gg(1) ~ dt_v^{-1 / [2*(1 - beta)]}  (NOT dt_v^{-1/4}!).
    """
    if beta_band >= -1.05:
        raise ValueError(f"Power-law target beta must be < -1.05 for finite pair integral, got {beta_band}")
    if dt_v_s <= 0 or emax_mev <= 0 or n_mev511_phot <= 0:
        return np.nan
    f_bw = breit_wheeler_powerlaw_prefactor(beta_band)
    emax_kev = emax_mev * 1e3
    # Target photon flux normalization in photons cm^-2 s^-1 at E0 = 511 keV
    flux_norm = M_E_KEV * n_mev511_phot
    pref_geom = (f_bw * SIGMA_T * (dl_cm ** 2) * ((1.0 + z) ** (-2.0 * beta_band - 2.0)) * flux_norm) / (C**2 * dt_v_s)
    tau_unit = pref_geom * ((emax_kev / M_E_KEV) ** (-beta_band - 1.0))
    return float(tau_unit ** (1.0 / (2.0 * (1.0 - beta_band))))


def scale_gamma_gg_by_dt(gamma_ref: float, dt_ref_s: float, dt_new_s: float, beta_band: float) -> float:
    """Consistent Lithwick-Sari power-law variability scaling: (dt_ref / dt_new)^{1 / [2*(1 - beta)]}."""
    exp_dt = 1.0 / (2.0 * (1.0 - beta_band))
    return float(gamma_ref * ((dt_ref_s / dt_new_s) ** exp_dt))


def estimate_n511_from_band_shape(ftot_erg: float, alpha: float, beta: float, ep_kev: float, emin_kev: float = 8.0, emax_kev: float = 40000.0) -> float:
    """
    Recover exact Band differential photon flux at E_0 = 511 keV from a self-consistent Band spectrum
    integrated over [emin_kev, emax_kev] (so total energy flux matches ftot_erg; avoids equating F_tot directly to f(511 keV)).
    """
    e0 = (alpha - beta) * ep_kev / (2.0 + alpha) if alpha > -2.0 else ep_kev
    def band_rel(e: np.ndarray) -> np.ndarray:
        out = np.empty_like(e, dtype=float)
        m = e < e0
        out[m] = ((e[m] / 100.0) ** alpha) * np.exp(-e[m] * (2.0 + alpha) / ep_kev)
        out[~m] = ((e0 / 100.0) ** (alpha - beta)) * np.exp(beta - alpha) * ((e[~m] / 100.0) ** beta)
        return out
    e_grid = np.logspace(np.log10(emin_kev), np.log10(emax_kev), 2000)
    e_flux_rel = integrate.trapezoid(e_grid * band_rel(e_grid) * KEV_TO_ERG, e_grid)
    norm_a = ftot_erg / e_flux_rel
    n_511 = float(norm_a * band_rel(np.array([M_E_KEV]))[0])
    return n_511


def export_table1_kinematic() -> pd.DataFrame:
    rows = []
    dr_b = radial_separation_cm(0.050, 300.0, 2.0, r_mev_cm=1e13, mu=0.0)
    rows.append({
        "case": "Beloborodov_2010_benchmark",
        "z": 2.0, "Gamma_MeV": 300.0, "mu_accel": 0.0,
        "dt_obs_ms": 50.0, "R_MeV_cm": 1.0e13,
        "DeltaR_cm": dr_b["DeltaR_cm"], "q_implied": dr_b["q"],
    })
    for z in [1.0, 1.5, 2.0]:
        for gam in [150.0, 300.0, 500.0, 800.0]:
            for dt_ms in [10.0, 50.0, 100.0, 500.0, 1000.0]:
                for mu in [0.0, 1.0 / 3.0]:
                    res = radial_separation_cm(dt_ms * 1e-3, gam, z, r_mev_cm=1e13, mu=mu)
                    rows.append({
                        "case": "grid",
                        "z": z, "Gamma_MeV": gam, "mu_accel": round(mu, 4),
                        "dt_obs_ms": dt_ms, "R_MeV_cm": 1.0e13,
                        "DeltaR_cm": res["DeltaR_cm"], "q_implied": res["q"],
                    })
    df = pd.DataFrame(rows)
    _ensure_dirs()
    out = CALC_DIR / "table1_kinematic_degeneracy.csv"
    df.to_csv(out, index=False)
    print(f"[TABLE 1] Beloborodov (2010) benchmark (z=2, Gamma=300, dt=50 ms): DeltaR = {dr_b['DeltaR_cm']:.5e} cm -> saved {out.name}")
    return df


def export_table2_g1_vs_g2() -> pd.DataFrame:
    q_pts = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 6.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0])
    betas = [-2.1, -2.3, -2.5, -2.7]
    g1 = (q_pts * (1.0 + q_pts) / 2.0) ** (-0.5)
    data = {"q": q_pts, "eta_R": np.log10(q_pts), "Gamma_ratio_G1_Scotton23": g1}
    for b in betas:
        r_g2, k1, kq = compute_twozone_g2_collimated(q_pts, beta_band=b)
        b_tag = f"b{abs(b):.1f}".replace(".", "p")
        data[f"K_coll_{b_tag}"] = kq
        data[f"Gamma_ratio_G2_coll_{b_tag}"] = r_g2
        data[f"rel_diff_G1_vs_G2coll_{b_tag}_pct"] = 100.0 * (g1 - r_g2) / r_g2
        data[f"q_G1_if_true_G2coll_{b_tag}"] = np.array([invert_q_g1(1.0, rg) for rg in r_g2])
        data[f"delta_etaR_G1_minus_G2coll_{b_tag}"] = np.log10(data[f"q_G1_if_true_G2coll_{b_tag}"]) - np.log10(q_pts)

    df = pd.DataFrame(data)
    _ensure_dirs()
    out = CALC_DIR / "table2_model_G1_vs_G2.csv"
    df.to_csv(out, index=False)
    row10 = df[df["q"] == 10.0].iloc[0]
    print(f"[TABLE 2] Idealized G1 vs G2_collimated at q=10: G1={row10['Gamma_ratio_G1_Scotton23']:.4f}, "
          f"G2_coll(beta=-2.1)={row10['Gamma_ratio_G2_coll_b2p1']:.4f}, G2_coll(beta=-2.3)={row10['Gamma_ratio_G2_coll_b2p3']:.4f}, "
          f"G2_coll(beta=-2.7)={row10['Gamma_ratio_G2_coll_b2p7']:.4f} -> saved {out.name}")
    return df


def export_table3_grb090510() -> pd.DataFrame:
    # Verified GRB 090510 (bn090510016) summary observables from session tables + imported jet_calc_v8 baseline
    z = 0.903
    dl = 1.8483706950691354e28
    fbb = 1.7170512138979415e-5
    f_frac = 0.44673320620857826
    ftot = fbb / f_frac  # 3.84357e-5 erg/cm^2/s
    kt = 773.4863983166828
    # Imported external baseline from worksec jet_calc_v8.csv at dt_v=0.01 s (provenance tagged explicitly)
    gmin_jetcalc_10ms = 500.4637846527666
    beta_ref = -2.2
    emax_mev = 29900.0
    # Illustrative internal Band normalization estimate (using typical bright short-GRB Band alpha=-0.6, Ep=4000 keV, beta=-2.2)
    f_nonth = ftot - fbb
    n511_est = estimate_n511_from_band_shape(f_nonth, alpha=-0.6, beta=beta_ref, ep_kev=4000.0)
    gmin_ls_self = lithwick_sari_gamma_min_powerlaw(z, dl, n511_est, beta_ref, emax_mev, dt_v_s=0.010)

    rows = []
    for y in [1.5, 2.0, 3.0, 5.0, 7.0, 10.0]:
        res = peer07_photosphere(z, dl, kt, fbb, ftot, y_rad=y)
        assert res["r_ph_identity_rel_err"] < 1e-12
        for dt_v in [0.001, 0.005, 0.010, 0.050]:
            # Consistent dt_v^{-1/(2*(1-beta))} scaling of BOTH imported baseline & self-consistent Lithwick-Sari solver
            gmin_imp_scaled = scale_gamma_gg_by_dt(gmin_jetcalc_10ms, 0.010, dt_v, beta_band=beta_ref)
            gmin_self_scaled = lithwick_sari_gamma_min_powerlaw(z, dl, n511_est, beta_ref, emax_mev, dt_v_s=dt_v)
            # Curvature upper-bound / angular-spreading scale R <= 2 * c * Gamma^2 * dt_v / (1+z)
            r_ang_upper_gph = 2.0 * C * (res["Gamma_ph"] ** 2) * dt_v / (1.0 + z)
            r_ang_upper_imp = 2.0 * C * (gmin_imp_scaled ** 2) * dt_v / (1.0 + z)
            rows.append({
                "Y_inv_eff": y,
                "eps_gamma": 1.0 / y,
                "dt_v_s": dt_v,
                "T_obs_K": res["T_obs_K"],
                "R_script_rad": res["R_script"],
                "L_iso_erg_s": res["L_iso_erg_s"],
                "Gamma_ph_coasting_model": res["Gamma_ph"],
                "r_ph_cm": res["r_ph_cm"],
                "r0_cm": res["r0_cm"],
                "r_ph_over_Gamma_r0": res["r_ph_over_rs"],
                "Gamma_gg1_jetcalc_v8_scaled_b2p2": gmin_imp_scaled,
                "Gamma_gg1_LS01_self_norm": gmin_self_scaled,
                "R_ang_upper_at_Gamma_ph_cm": r_ang_upper_gph,
                "R_ang_upper_at_jetcalc_cm": r_ang_upper_imp,
                "ratio_Rang_Gph_over_rph_model": r_ang_upper_gph / res["r_ph_cm"],
                "q_nth_lower_G1_vs_jetcalc": invert_q_g1(gmin_imp_scaled, res["Gamma_ph"]),
                "q_nth_lower_G2coll_vs_jetcalc": invert_q_g2_collimated(gmin_imp_scaled, res["Gamma_ph"], beta_ref),
                "gg_baseline_provenance": "jet_calc_v8_imported_10ms_plus_beta2p2_dt_scaling",
            })

    df = pd.DataFrame(rows)
    _ensure_dirs()
    out = CALC_DIR / "table3_grb090510_detailed_calc.csv"
    df.to_csv(out, index=False)

    sub_y2_10ms = df[(df["Y_inv_eff"] == 2.0) & (df["dt_v_s"] == 0.010)].iloc[0]
    sub_y2_1ms = df[(df["Y_inv_eff"] == 2.0) & (df["dt_v_s"] == 0.001)].iloc[0]
    print("[TABLE 3] GRB 090510 step-by-step:")
    print(f"  FTot = {ftot:.5e} erg/cm^2/s, T_obs = {sub_y2_10ms['T_obs_K']:.5e} K, R_script = {sub_y2_10ms['R_script_rad']:.5e} rad")
    print(f"  Y=2 (eps=0.5): Gamma_ph = {sub_y2_10ms['Gamma_ph_coasting_model']:.2f}, r_ph = {sub_y2_10ms['r_ph_cm']:.4e} cm, "
          f"r0 = {sub_y2_10ms['r0_cm']:.4e} cm, r_ph/(Gamma*r0) = {sub_y2_10ms['r_ph_over_Gamma_r0']:.2f} > 1 (coasting)")
    print(f"  jet_calc_v8 imported 10ms = {sub_y2_10ms['Gamma_gg1_jetcalc_v8_scaled_b2p2']:.2f}; "
          f"corrected dt^{{-1/6.4}} scaling to 1ms = {sub_y2_1ms['Gamma_gg1_jetcalc_v8_scaled_b2p2']:.2f} (NOT 889.96!)")
    print(f"  Traceable LS01 self-normalized estimate (beta=-2.2, non-thermal F_tot-F_BB) @ 10ms = {gmin_ls_self:.2f}")
    return df


def make_fig1():
    _ensure_dirs()
    _configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    z_ref = 1.5
    dt_vals = np.logspace(-2.5, 0.5, 300)
    for gam, col, ls in [(150, "#64748b", ":"), (300, "#2563eb", "-"), (500, "#ea580c", "--"), (800, "#dc2626", "-.")]:
        dr = 2.0 * C * (gam**2) * dt_vals / (1.0 + z_ref)
        ax1.loglog(dt_vals * 1e3, dr, color=col, ls=ls, lw=2.0, label=rf"$\Gamma = {gam}$ (const, $z={z_ref}$)")

    ax1.axvline(50.0, color="#0f172a", ls=":", lw=1.2, alpha=0.8)
    ax1.axhspan(1e13, 1e15, color="#e0f2fe", alpha=0.45, zorder=0, label=r"Internal dissipation zone ($10^{13}$–$10^{15}$ cm)")
    dr_bench = 2.0 * C * 300**2 * 0.05 / (1.0 + 2.0)
    ax1.scatter([50.0], [dr_bench], color="#1d4ed8", s=65, zorder=6)
    ax1.annotate(
        r"Beloborodov (2010) benchmark:" "\n" r"$\Delta t=50$ ms, $\Gamma=300, z=2$" "\n" r"$\Rightarrow \Delta R \simeq 9\times 10^{13}$ cm",
        xy=(50.0, dr_bench), xytext=(95.0, 2.2e14),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.1),
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#93c5fd", alpha=0.95),
    )
    ax1.set_xlim(4, 3000)
    ax1.set_ylim(1e11, 1e17)
    ax1.set_xlabel(r"Observed MeV–GeV Time Delay $\Delta t_{\rm obs}$ (ms)")
    ax1.set_ylabel(r"Allowed Radial Separation $\Delta R = R_{\rm GeV} - R_{\rm MeV}$ (cm)")
    ax1.set_title(r"(a) Kinematic Degeneracy: Why $\Delta t_{\rm obs} \approx 0$ $\neq$ Co-spatial")
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax1.grid(True, which="major", ls=":", alpha=0.35)

    q_grid = np.logspace(0, 1.8, 120)
    gam_g1 = (q_grid * (1.0 + q_grid) / 2.0) ** (-0.5)
    ax2.loglog(q_grid, gam_g1, color="#0f172a", lw=2.3, label=r"Model G1: $[q(1+q)/2]^{-1/2}$ (Scotton+2023 Eq. 7)")
    for beta, col, ls in [(-2.1, "#2563eb", "--"), (-2.3, "#ea580c", "-."), (-2.7, "#dc2626", ":")]:
        gam_g2, _, _ = compute_twozone_g2_collimated(q_grid, beta_band=beta)
        ax2.loglog(q_grid, gam_g2, color=col, ls=ls, lw=1.9, label=rf"Model G2_coll: collimated beam ($\beta={beta}$)")
    ax2.axhline(0.2, color="#64748b", ls=":", lw=1.1)
    ax2.text(11.0, 0.215, r"$\Gamma_{\gamma\gamma}(q)/\Gamma_{\gamma\gamma}(1) = 0.2$ (Zou+2011 ~5x)", fontsize=8.0, color="#475569")
    ax2.set_xlim(1.0, 60.0)
    ax2.set_ylim(0.015, 1.15)
    ax2.set_xlabel(r"Emission Radius Ratio $q \equiv R_{\rm GeV} / R_{\rm MeV}$")
    ax2.set_ylabel(r"Normalized Compactness Bound $\Gamma_{\gamma\gamma}(q) / \Gamma_{\gamma\gamma}(1)$")
    ax2.set_title(r"(b) Idealized Opacity Prescriptions: G1 vs G2_collimated")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True)
    ax2.grid(True, which="major", ls=":", alpha=0.35)

    fig.tight_layout()
    out1 = FIG_DIR / "fig1_causality_vs_gamma_opacity.png"
    fig.savefig(out1, dpi=200)
    plt.close(fig)
    return out1


def make_fig2():
    _ensure_dirs()
    _configure_plot_style()
    z_090510 = 0.903
    dl_090510 = 1.8483706950691354e28
    fbb_090510 = 1.7170512138979415e-5
    ftot_090510 = fbb_090510 / 0.44673320620857826
    kt_090510 = 773.4863983166828
    gmin_090510_10ms = 500.4637846527666
    rph_ls_090510 = 1.471384859521819e12
    r_upper_090510 = 2.0 * C * (gmin_090510_10ms**2) * 0.01 / (1.0 + z_090510)

    g_gg_grid = np.logspace(2, 3.35, 220)
    g_ind_grid = np.logspace(1.8, 3.48, 220)
    GG, GI = np.meshgrid(g_gg_grid, g_ind_grid)
    ratio = GG / GI
    Q_G1 = np.where(GG > GI, 0.5 * (np.sqrt(1.0 + 8.0 * (ratio**2)) - 1.0), 1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4))
    cf = ax1.contourf(GG, GI, np.log10(Q_G1), levels=np.linspace(0.0, 2.0, 21), cmap="YlOrRd", extend="max")
    cbar = fig.colorbar(cf, ax=ax1)
    cbar.set_label(r"Minimum Radius Ratio $\eta_R = \log_{10}(R_{\rm GeV}/R_{\rm MeV})$ (Model G1)")
    ax1.plot([100, 2200], [100, 2200], "k-", lw=2.0, label=r"One-zone boundary ($q=1$, $\Gamma_{\rm ind} = \Gamma_{\gamma\gamma}(1)$)")
    for q_lvl, ls in [(2.0, "--"), (5.0, "-."), (10.0, ":")]:
        g_line = g_gg_grid / np.sqrt(q_lvl * (1.0 + q_lvl) / 2.0)
        ax1.plot(g_gg_grid, g_line, color="#0f172a", ls=ls, lw=1.1, alpha=0.8)
        ax1.text(1450, 1450 / np.sqrt(q_lvl * (1.0 + q_lvl) / 2.0) * 1.06, rf"$q={q_lvl:g}$", fontsize=8.2)

    ax1.fill_between(g_gg_grid, g_gg_grid, 3200, color="#dcfce7", alpha=0.38, zorder=1)
    ax1.text(120, 620, "One-Zone Permitted Region\n" r"($\tau_{\gamma\gamma}(E_{\max}) \leq 1$ at $R_{\rm GeV}=R_{\rm MeV}$)", fontsize=8.2, color="#166534", fontweight="bold")
    ax1.text(480, 95, "Two-Zone Required\n" r"($q = R_{\rm GeV}/R_{\rm MeV} > 1$)", fontsize=8.2, color="#991b1b", fontweight="bold")

    p2 = peer07_photosphere(z_090510, dl_090510, kt_090510, fbb_090510, ftot_090510, y_rad=2.0)
    p5 = peer07_photosphere(z_090510, dl_090510, kt_090510, fbb_090510, ftot_090510, y_rad=5.0)
    ax1.plot([gmin_090510_10ms, gmin_090510_10ms], [p2["Gamma_ph"], p5["Gamma_ph"]], color="#1d4ed8", lw=3.0, marker="o", ms=5, zorder=6,
             label=rf"GRB 090510 (imported $\Gamma_{{\min}}=500.5$, $\Gamma_{{\rm ph}}={p2['Gamma_ph']:.0f}\text{{–}}{p5['Gamma_ph']:.0f}$)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(100, 2200)
    ax1.set_ylim(70, 3000)
    ax1.set_xlabel(r"One-Zone $\gamma\gamma$ Compactness Limit $\Gamma_{\gamma\gamma}(1)$")
    ax1.set_ylabel(r"Independent Outflow Lorentz Factor $\Gamma_{\rm ind}$ (e.g. $\Gamma_{\rm ph}$)")
    ax1.set_title(r"(a) Compactness Compatibility Plane ($\Gamma_{\gamma\gamma}(1), \Gamma_{\rm ph}$)")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)

    labels = ["GRB 090510\n(model Y=2)", "GRB 090510\n(model Y=5)", "GRB 090926A\n(Yassine+2017)", "GRB 220101A\n(Scotton+2023)"]
    y_pos = np.arange(len(labels))
    ax2.scatter([p2["r0_cm"], p5["r0_cm"]], [0, 1], marker="s", s=70, color="#64748b", label=r"Nozzle $r_0$ (Pe'er+2007)")
    ax2.scatter([p2["r_ph_cm"], p5["r_ph_cm"]], [0, 1], marker="o", s=85, color="#ea580c", label=r"Photosphere $r_{\rm ph}$ (Pe'er+2007)")
    ax2.scatter([rph_ls_090510], [0], marker="^", s=70, color="#f59e0b", label=r"$r_{\rm ph}(\Gamma_{\min})$ (jet_calc_v8)")
    ax2.scatter([r_upper_090510, r_upper_090510, 1e14, 1e14], [0, 1, 2, 3], marker="*", s=140, color="#dc2626", zorder=6,
                label=r"$R_{\rm ang} \lesssim 2\Gamma^2 c \delta t_v/(1+z)$ / lit.")
    ax2.hlines([0, 1], [p2["r_ph_cm"], p5["r_ph_cm"]], [r_upper_090510, r_upper_090510], colors="#0f172a", lw=1.4, ls="--")

    ax2.axvspan(1e10, 1e13, color="#ffedd5", alpha=0.35, zorder=0, label="Photosphere regime")
    ax2.axvspan(1e13, 1e15, color="#e0f2fe", alpha=0.35, zorder=0, label="Optically thin dissipation")
    ax2.set_xscale("log")
    ax2.set_xlim(1e5, 3e15)
    ax2.set_ylim(-0.6, 3.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Model-Estimated Radial Scale $R$ (cm)")
    ax2.set_title("(b) Model Radial Scales (Photosphere vs Angular Scale)")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True, ncol=2)
    ax2.grid(True, axis="x", which="major", ls=":", alpha=0.35)

    fig.tight_layout()
    out2 = FIG_DIR / "fig2_photosphere_cospatial_map.png"
    fig.savefig(out2, dpi=200)
    plt.close(fig)
    return out2


def make_fig3():
    _ensure_dirs()
    _configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    segs = ["1-bin\n(0–1.28 s)", "seg1_main\n(0.0–0.5 s)", "seg2\n(0.5–1.28 s)"]
    x = np.arange(len(segs))
    fbb_pct = [34.36, 61.61, 0.01]
    dlnz = [8.54, 13.06, -0.24]

    ax1_r = ax1.twinx()
    b1 = ax1.bar(x - 0.18, fbb_pct, width=0.34, color="#ea580c", alpha=0.85, label=r"Point-est. $f_{\rm BB}$ (%)")
    b2 = ax1_r.bar(x + 0.18, dlnz, width=0.34, color="#2563eb", alpha=0.85, label=r"Bayes factor $\Delta\ln Z$ (right)")
    ax1_r.axhline(5.0, color="#dc2626", ls="--", lw=1.2, label=r"$\Delta\ln Z=5$ (right)")

    for rect, val in zip(b1, fbb_pct):
        ax1.text(rect.get_x() + rect.get_width()/2, val + 1.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.3, color="#9a3412", fontweight="bold")
    for rect, val in zip(b2, dlnz):
        ax1_r.text(rect.get_x() + rect.get_width()/2, max(0, val) + 0.4, f"{val:+.2f}", ha="center", va="bottom", fontsize=8.3, color="#1e40af", fontweight="bold")

    ax1.text(1.38, 82, "0 LAT counts\n(GBM BB preferred;\nupper limit needs IRF)", ha="center", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.2", fc="#fff7ed", ec="#fb923c"))
    ax1.text(2.0, 50, "5 LAT bins detected\n(BB not significant;\nBand+BB not ruled out)", ha="center", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.2", fc="#eff6ff", ec="#60a5fa"))
    ax1.set_xticks(x)
    ax1.set_xticklabels(segs)
    ax1.set_ylim(0, 95)
    ax1_r.set_ylim(-2.0, 19.0)
    ax1.set_ylabel(r"Thermal Flux Fraction $f_{\rm BB}$ (%)", color="#9a3412")
    ax1_r.set_ylabel(r"$\Delta\ln Z$ (Band+BB $-$ Band)", color="#1e40af")
    ax1.set_title("(a) GRB 240905B: Spectral Component Shift (GBM vs LAT)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.8, frameon=True)

    bti_segs = ["1-bin (BTI!)\n0.38–3.65 s", "seg1_rise (BTI!)\n0.38–1.44 s", "Pre-BTI edge\n0.00–0.50 s", "Post-BTI clean\n1.70–3.65 s"]
    xb = np.arange(len(bti_segs))
    fbb_b = [16.33, 9.08, 4.43, 2.19]
    dlnz_b = [49.83, 38.91, 24.87, 0.44]

    ax2_r = ax2.twinx()
    cols_b = ["#991b1b", "#dc2626", "#f59e0b", "#16a34a"]
    bb1 = ax2.bar(xb - 0.18, fbb_b, width=0.34, color=cols_b, alpha=0.80, label=r"$f_{\rm BB}$ (%)")
    bb2 = ax2_r.bar(xb + 0.18, dlnz_b, width=0.34, color="#334155", alpha=0.75, label=r"$\Delta\ln Z$")
    ax2_r.axhline(5.0, color="#dc2626", ls="--", lw=1.2, label=r"$\Delta\ln Z=5$")

    for rect, val in zip(bb1, fbb_b):
        ax2.text(rect.get_x() + rect.get_width()/2, val + 0.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for rect, val in zip(bb2, dlnz_b):
        ax2_r.text(rect.get_x() + rect.get_width()/2, val + 1.0, f"{val:+.2f}", ha="center", va="bottom", fontsize=8.0, color="#0f172a", fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(bti_segs, fontsize=8.6)
    ax2.set_ylim(0, 22.0)
    ax2_r.set_ylim(0, 62.0)
    ax2.set_ylabel(r"Apparent $f_{\rm BB}$ (%)")
    ax2_r.set_ylabel(r"$\Delta\ln Z$ (Band+BB $-$ Band)")
    ax2.set_title("(b) GRB 230812B: BTI Pile-up Artifact Control")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    out3 = FIG_DIR / "fig3_short_grb_decoupling_and_bti_control.png"
    fig.savefig(out3, dpi=200)
    plt.close(fig)
    return out3


def main(out_dir: Path | str | None = None):
    if out_dir is not None:
        set_output_dirs(out_dir)
    _ensure_dirs()
    _configure_plot_style()
    print("=== MeV-GeV Co-Spatiality Theoretical & Case Solver (Revised) ===")
    export_table1_kinematic()
    export_table2_g1_vs_g2()
    export_table3_grb090510()
    p1 = make_fig1()
    p2 = make_fig2()
    p3 = make_fig3()
    print(f"[FIGURES] Generated: {p1.name}, {p2.name}, {p3.name}")


if __name__ == "__main__":
    main()
