# -*- coding: utf-8 -*-
"""Regression & unit tests for grb_project.pulse_slicing, BTI boundaries, and grb_project.cospatial."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from astropy.io import fits
import numpy as np


class CospatialAndBTIRegressionTests(unittest.TestCase):
    def test_imports_have_no_filesystem_side_effects(self) -> None:
        from grb_project import pulse_slicing  # noqa: F401
        from grb_project.cospatial import bayesian, fullsample, real_rsp_joint, runner, theory  # noqa: F401

        reg, _ = pulse_slicing.load_bti_intervals("bn230812790")
        self.assertIn((0.5, 1.7), reg)

    def test_pipeline_cli_parsers_for_new_subcommands(self) -> None:
        from grb_project.pipeline import parse_args

        args_slice = parse_args(["slice-pulses", "bn230812790", "--exclude-intervals", "0.5-1.7"])
        self.assertEqual(args_slice.command, "slice-pulses")
        self.assertEqual(args_slice.bursts, ["bn230812790"])

        args_cosp = parse_args(["cospatial", "--task", "bayesian", "--out-dir", "/tmp/cosp_out"])
        self.assertEqual(args_cosp.command, "cospatial")
        self.assertEqual(args_cosp.task, "bayesian")

    def test_r1_shared_gamma_joint_marginalization(self) -> None:
        from grb_project.cospatial import bayesian as b02

        gamma_bi = np.r_[np.full(750, 200.0), np.full(750, 800.0)]
        q_false = 0.5 * (np.sqrt(1.0 + 8.0 * (800.0 / 200.0) ** 2) - 1.0)
        lag = 2.0 * 1e14 * (q_false - 1.0) / (2.0 * b02.C * (800.0 ** 2))
        obs_bi = b02.BurstObservables(
            "R1_shared_gamma", "case_I_cutoff", 1.0, 800.0, 0.03,
            gamma_bi, dt_lag_s=lag, sigma_lag_s=0.002, r_mev_cm=1e14, sigma_ln_sys=0.03,
        )
        res_bi = b02.infer_posterior_eta_r(obs_bi, model="G1", eta_grid=np.linspace(0.0, 2.5, 600))
        self.assertTrue(1.03 <= res_bi["q_lo68"] < res_bi["q_med"] < res_bi["q_hi68"] <= 1.19)

    def test_r2_lorentz_collimation_and_breit_wheeler(self) -> None:
        from grb_project.cospatial import theory as t01

        gamma_t = 300.0
        beta_bulk = np.sqrt(1.0 - 1.0 / gamma_t ** 2)
        for x in (1.0, 2.0, 10.0, 30.0):
            cos_tp = (x * x - 1.0) / (x * x + 1.0)
            exact = (1.0 - beta_bulk) * (1.0 - cos_tp) / (1.0 + beta_bulk * cos_tp)
            small = 1.0 / (2.0 * (gamma_t ** 2) * (x ** 2))
            self.assertLess(abs(exact / small - 1.0), 1e-4)
        r_g2, _, _ = t01.compute_twozone_g2_collimated(np.array([1.0, 10.0]), beta_band=-2.2)
        f_bw = t01.breit_wheeler_powerlaw_prefactor(-2.2)
        self.assertGreater(f_bw, 0.0)
        self.assertLess(abs(r_g2[1] - 10.0 ** (-5.4 / 6.4)), 1e-8)

    def test_r3_lithwick_sari_powerlaw_scaling(self) -> None:
        from grb_project.cospatial import theory as t01

        g_1ms = t01.scale_gamma_gg_by_dt(500.4637846527666, 0.010, 0.001, beta_band=-2.2)
        self.assertLess(abs(g_1ms - 717.17), 0.02)

    def test_r4_bti_strict_boundary_exclusion(self) -> None:
        from grb_project import pulse_slicing as s04

        ev1 = np.full(100, 0.505)
        r4a = s04.detect_cuts_excluding_bti(ev1, np.poly1d([0.0]), 0.0, 2.0, [(0.5, 1.7)], dt=0.064)
        self.assertEqual(len(r4a["peak_rates"]), 0)
        self.assertEqual(sum(s["src_counts"] for s in r4a["segments"]), 0)

        ev2 = np.concatenate([np.full(100, 0.508), np.full(100, 1.702)])
        r4b = s04.detect_cuts_excluding_bti(ev2, np.poly1d([0.0]), 0.0, 2.0, [(0.506, 1.704)], dt=0.064)
        self.assertEqual(sum(s["src_counts"] for s in r4b["segments"]), 0)

    def test_r5_and_r14_non_detection_mvt_and_lat_trigtime(self) -> None:
        from grb_project.cospatial import fullsample as w03

        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            gbm_dir = td / "GBM_data" / "bnmock"
            res_dir = td / "res"
            gbm_dir.mkdir(parents=True)
            mf = res_dir / "bnmock" / "band" / "reproducibility" / "m" / "manifest.json"
            mf.parent.mkdir(parents=True)
            mf.write_text('{"detectors": ["n0"]}', encoding="utf-8")

            ts = np.arange(-20.0, 21.0, 0.01) + 0.000123
            c1 = fits.Column(name="TIME", format="D", array=ts)
            c2 = fits.Column(name="PHA", format="J", array=np.zeros_like(ts, dtype=np.int32))
            e1 = fits.Column(name="E_MIN", format="D", array=np.array([10.0]))
            e2 = fits.Column(name="E_MAX", format="D", array=np.array([100.0]))
            pri = fits.PrimaryHDU()
            pri.header["TRIGTIME"] = 0.0
            evh = fits.BinTableHDU.from_columns([c1, c2], name="EVENTS")
            ebh = fits.BinTableHDU.from_columns([e1, e2], name="EBOUNDS")
            fits.HDUList([pri, evh, ebh]).writeto(gbm_dir / "glg_tte_n0_bnmock_v00.fit")

            orig_root, orig_res = w03.ROOT, w03.RESULTS_V8
            try:
                w03.ROOT, w03.RESULTS_V8 = td, res_dir
                r5 = w03.compute_gbm_mvt_and_lc("bnmock", "-20--10,11-20", {"t0": 0.0, "t1": 10.0})
                self.assertTrue(np.isnan(r5["dt_mvt_s"]))
                self.assertEqual(r5["dt_mvt_status"], "UNRESOLVED_NO_VARIABILITY")
                self.assertFalse(r5["gbm_peak_detected"])

                lat_dir = res_dir / "bnmock" / "lat"
                lat_dir.mkdir(parents=True)
                lc = [
                    fits.Column(name="TIME", format="D", array=np.array([1003.0, 1006.0, 1012.0])),
                    fits.Column(name="ENERGY", format="D", array=np.array([500.0, 1500.0, 10000.0])),
                    fits.Column(name="RA", format="D", array=np.array([0.0, 0.0, 0.0])),
                    fits.Column(name="DEC", format="D", array=np.array([0.0, 0.0, 0.0])),
                ]
                lev = fits.BinTableHDU.from_columns(lc, name="EVENTS")
                lev.header["TSTART"] = 1002.0
                lev.header["TRIGTIME"] = 1000.0
                fits.HDUList([fits.PrimaryHDU(), lev]).writeto(lat_dir / "prompt_selection_new_LAT_0.fit")
                r14 = w03.extract_prompt_lat_photons(
                    "bnmock", 0.0, 0.0, {"t0": 0.0, "t1": 10.0}, gbm_trigtime=1000.0, bti_windows=[(5.5, 6.5)]
                )
                self.assertEqual(r14["lat_times_psf"].tolist(), [3.0])
                self.assertEqual(r14["e_max_psf_mev"], 500.0)
                self.assertEqual(r14["time_ref_status"], "FT1_TRIGTIME_HEADER")
            finally:
                w03.ROOT, w03.RESULTS_V8 = orig_root, orig_res


if __name__ == "__main__":
    unittest.main()
