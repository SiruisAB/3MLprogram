from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from grb_project import config, gbm_core, lightcurves, pipeline, project, pulse_slicing


class AuditFixTests(unittest.TestCase):
    def test_run_overrides_forwards_timeout_and_effective_area(self):
        cfg = config.GRBProjectConfig(
            model_fit_timeout_s=240.0,
            effective_area_correction=False,
            effective_area_bounds=(0.85, 1.15),
            effective_area_prior="uniform",
            effective_area_sigma=0.08,
        )
        ov = config.run_overrides_from_config(cfg)
        self.assertEqual(ov.model_fit_timeout_s, 240.0)
        self.assertFalse(ov.effective_area_correction)
        self.assertEqual(ov.effective_area_bounds, (0.85, 1.15))
        self.assertEqual(ov.effective_area_prior, "uniform")
        self.assertEqual(ov.effective_area_sigma, 0.08)

    def test_selector_excludes_off_axis_nai_but_keeps_nearest_bgo(self):
        from grb_project.gbm_selector import select_best_detectors

        # With spacecraft Z on the north pole, a source on -Z is outside all NaI cones.
        selected = select_best_detectors(0, 0, 0, 90, 0, -90)
        self.assertEqual(len(selected), 1)
        self.assertTrue(selected[0].startswith("b"))
        self.assertEqual(select_best_detectors(0, 0, 0, 90, 0, 89), ["n0", "n6", "b0"])

    def test_gbm_paths_match_between_config_and_session(self):
        from grb_project.session import AnalysisSessionState

        env = {"GRB_DATA_DIR": "custom_data", "GRB_RESULT_ROOT": "out", "GRB_CATALOG_XLS": "c.xls"}
        with mock.patch.dict(os.environ, env):
            cfg = config.GRBProjectConfig()
            for state in (cfg, AnalysisSessionState()):
                self.assertEqual(state.data_dir, "custom_data")
                self.assertEqual(state.result_root, "out")
                self.assertEqual(state.catalog_xls, "c.xls")
            self.assertEqual(cfg.gbm_download_dir, cfg.data_dir)

    def test_pha_names_preserve_distinct_subcentisecond_bins(self):
        for tag in (None, "a/b"):
            first = gbm_core._gbm_pha_stem("n3", 0.381, 0.382, tag)
            second = gbm_core._gbm_pha_stem("n3", 0.382, 0.383, tag)
            self.assertNotEqual(first, second)
            self.assertNotIn("/", first)

    def test_cli_preview_uses_overrides_and_defaults_without_running_fit(self):
        with mock.patch.object(pipeline, "main") as run, mock.patch("builtins.print") as printed:
            pipeline.cli_main(["--models", "band+bb", "--model-timeout-s", "30", "--dry-run"])
            preview = printed.call_args.args[0]
            self.assertEqual(preview["models"], ["band+bb"])
            self.assertEqual(preview["model_fit_timeout_s"], 30)
            self.assertTrue(preview["effective_area_correction"])
            pipeline.cli_main(["--show-config", "--no-effective-area-correction", "--result-root", "abc"])
            cfg = printed.call_args.args[0]
            self.assertFalse(cfg.effective_area_correction)
            self.assertEqual(cfg.result_root, "abc")
            run.assert_not_called()

    def test_bad_background_fails_segment_instead_of_dropping_detector(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            sys.modules, {"threeML": types.SimpleNamespace(DataList=mock.Mock())}
        ), mock.patch("grb_project.gbm_detector_selection.select_gbm_detectors", return_value=(["n1", "n0"],)), mock.patch.object(
            gbm_core, "_build_gbm_plugin_for_detector", side_effect=[object(), gbm_core.InvalidGBMBackground("n0 c92")]
        ), mock.patch.object(project, "_run_parallel_model_jobs") as worker:
            rows = project._run_gbm_analysis(
                grb_name="GRB241030A", bnname="bn241030242", result_dir=Path(td), gbm_dir=Path(td),
                source_dir=td, analysis_mode="gbm", background_interval="-60--15,215-270", source_interval="20-45",
                time_segments=[{"tstart": 20, "tstop": 45}], models=["band", "band+bb"], ra=0, dec=0,
                catalog_row=None, project_config=None, fixed_num_time_bins=None, run_overrides=None,
            )
        worker.assert_not_called()
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["analysis_status"], "failed")
            self.assertIn("n0 c92", row["analysis_note"])

    def test_single_model_uses_one_supervised_worker_with_timeout(self):
        worker = mock.Mock(return_value=[{"ok": True, "row": {"model": "band+bb"}}])
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            sys.modules, {"threeML": types.SimpleNamespace(DataList=mock.Mock())}
        ), mock.patch("grb_project.gbm_detector_selection.select_gbm_detectors", return_value=(["n6"],)), mock.patch.object(
            gbm_core, "_build_gbm_plugin_for_detector", return_value=object()
        ), mock.patch.object(project.mp, "get_all_start_methods", return_value=["fork"]), mock.patch.object(
            project, "_run_parallel_model_jobs", worker
        ):
            rows = project._run_gbm_analysis(
                grb_name="GRB230812B", bnname="bn230812790", result_dir=Path(td), gbm_dir=Path(td),
                source_dir=td, analysis_mode="gbm", background_interval="-20--5", source_interval="0-1",
                time_segments=[{"tstart": 0, "tstop": 1}], models=["band+bb"], ra=0, dec=0,
                catalog_row=None, project_config=None, fixed_num_time_bins=None,
                run_overrides=config.GRBRunOverrides(model_fit_timeout_s=12, parallel_models=False),
            )
        self.assertEqual(worker.call_args.args[1:], (1, 12))
        self.assertFalse(rows[0]["parallel_models"])

    @unittest.skipUnless("fork" in project.mp.get_all_start_methods(), "requires fork")
    def test_second_model_times_out_during_first_models_postprocessing(self):
        import time

        def fake_fit(model_str, sampling_done_callback):
            if model_str == "band":
                sampling_done_callback()
                time.sleep(1.35)
            else:
                time.sleep(1.05)
            return {"model": model_str}

        with mock.patch.dict(os.environ, {"GRB_POSTPROCESS_GRACE_S": "4"}), mock.patch(
            "grb_project.bayesian_fit._run_bayesian_analysis_for_model", side_effect=fake_fit
        ):
            outcomes = project._run_parallel_model_jobs(
                [{"model_str": "band"}, {"model_str": "band+bb"}], max_workers=2, timeout_s=0.65,
            )
        self.assertTrue(outcomes[0]["ok"], outcomes)
        self.assertIn("采样超过", outcomes[1]["error"])

    def test_apply_effective_area_correction_keeps_brightest_nai_fixed(self):
        class _FakePlugin:
            def __init__(self, net_cnt):
                self.observed_counts = np.array([net_cnt + 10.0])
                self.background_counts = np.array([10.0])
                self.calls = []

            def use_effective_area_correction(self, **kwargs):
                self.calls.append(kwargs)

        p_n3 = _FakePlugin(500.0)
        p_n6 = _FakePlugin(1200.0)
        p_b0 = _FakePlugin(2000.0)
        ref = gbm_core.apply_effective_area_correction(
            [p_n3, p_n6, p_b0],
            ["n3", "n6", "b0"],
            enabled=True,
            bounds=(0.8, 1.2),
            prior="gaussian",
            sigma=0.05,
        )
        self.assertEqual(ref, "n6")
        self.assertEqual(p_n6.calls, [])
        self.assertEqual(len(p_n3.calls), 1)
        self.assertEqual(len(p_b0.calls), 1)
        self.assertTrue(p_n3.calls[0]["use_gaussian_prior"])
        self.assertEqual(p_n3.calls[0]["sigma"], 0.05)

        single = _FakePlugin(100.0)
        self.assertIsNone(gbm_core.apply_effective_area_correction([single], ["n6"], enabled=True))
        self.assertEqual(single.calls, [])

    def test_restored_background_skips_redundant_set_background_interval(self):
        fake_ts = mock.MagicMock()
        fake_ts.get_background_parameters.return_value = {"p0": [1.0]}
        fake_plugin = mock.MagicMock(mask=[True], observed_counts=[2], background_counts=[1.0],
                                     background_count_errors=[0.5])
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            gbm_core, "_build_cspec_background"
        ), mock.patch.object(
            gbm_core, "TimeSeriesBuilder"
        ) as mock_tsb, mock.patch.object(
            gbm_core, "OGIPLike", return_value=fake_plugin
        ) as mock_ogip:
            mock_tsb.from_gbm_tte.return_value = fake_ts
            prev = os.getcwd()
            os.chdir(td)
            try:
                gbm_core._build_plugin_with_rsp(
                    det="n6",
                    rsp="r.rsp",
                    tte="t.fit",
                    cspec="c.pha",
                    background_parts=["-20--5", "50-100"],
                    bin_start=1.7,
                    bin_end=3.65,
                    source_interval="0.38-3.65",
                    time_series={},
                    file_tag="seg2_main",
                )
            finally:
                os.chdir(prev)
        fake_ts.set_background_interval.assert_not_called()
        fake_ts.write_pha_from_binner.assert_called_once_with(
            file_name="gbm_tte_n6_seg2_main_1.7_3.65",
            overwrite=True,
            force_rsp_write=True,
        )
        self.assertEqual(mock_ogip.call_args.args[1], "gbm_tte_n6_seg2_main_1.7_3.65.pha")

    def test_subtract_bti_intervals_removes_excluded_middle_span(self):
        sel = np.array([[0.384, 3.648]], dtype=float)
        kept = lightcurves._subtract_bti_intervals(sel, [(0.50, 1.70)])
        self.assertEqual(kept.shape, (2, 2))
        self.assertAlmostEqual(kept[0, 0], 0.384)
        self.assertAlmostEqual(kept[0, 1], 0.50)
        self.assertAlmostEqual(kept[1, 0], 1.70)
        self.assertAlmostEqual(kept[1, 1], 3.648)

    def test_pulse_slicing_metadata_resolves_grb_name_dir_and_suppresses_bti_wall_peaks(self):
        with tempfile.TemporaryDirectory() as td:
            root_dir = Path(td)
            grb_dir = root_dir / "GRB230812B"
            grb_dir.mkdir(parents=True)
            (grb_dir / "run_metadata.json").write_text(
                json.dumps(
                    {
                        "bnname": "bn230812790",
                        "grb_name": "GRB230812B",
                        "active_interval": "0.384-3.648",
                        "background_interval": "-24--5,350-400",
                    }
                ),
                encoding="utf-8",
            )
            meta = pulse_slicing.load_burst_metadata("bn230812790", root_dir)
            self.assertEqual(meta["grb_name"], "GRB230812B")
            self.assertEqual(meta["active_interval"], "0.384-3.648")

        # Rising/decaying ramp right next to truncated BTI walls should NOT trigger wall peaks
        rng = np.random.default_rng(7)
        # Monotonic decay from t=1.70 to t=3.65 (exponential decay after BTI)
        times = 1.70 + rng.exponential(scale=0.35, size=2500)
        times = times[times < 3.65]
        res = pulse_slicing.detect_peak_valley_cuts(
            times,
            np.poly1d([20.0]),
            1.70,
            3.65,
            dt=0.064,
            single_pulse_split=True,
            suppress_left_edge_peaks=True,
            suppress_right_edge_peaks=False,
        )
        self.assertEqual(len(res["peak_times"]), 0)
        self.assertGreaterEqual(len(res["segments"]), 1)

    def test_postprocess_grace_allows_finished_sampler_to_finish(self):
        orig_timeout = os.environ.get("GRB_POSTPROCESS_GRACE_S")
        try:
            self.assertEqual(project._postprocess_grace_s(5.0), 180.0)
            os.environ["GRB_POSTPROCESS_GRACE_S"] = "2.5"
            self.assertEqual(project._postprocess_grace_s(1.0), 2.5)
        finally:
            if orig_timeout is None:
                os.environ.pop("GRB_POSTPROCESS_GRACE_S", None)
            else:
                os.environ["GRB_POSTPROCESS_GRACE_S"] = orig_timeout

    def test_lat_extended_imports_cleanly_without_gtburst(self):
        script = (
            "import sys; sys.modules['GtBurst'] = None; "
            "sys.modules['GtBurst.dataHandling'] = None; "
            "import grb_project.lat_extended_three_ml as m; "
            "assert m._li_ma_significance(20, 10, 0.5) > 0"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_pipeline_dry_run_and_effective_area_flags(self):
        args = pipeline.parse_args(
            [
                "--grbs",
                "bn230812790",
                "--analysis-mode",
                "gbm",
                "--models",
                "band",
                "band+bb",
                "--model-timeout-s",
                "120",
                "--no-effective-area-correction",
                "--effective-area-prior",
                "uniform",
                "--effective-area-sigma",
                "0.1",
            ]
        )
        self.assertEqual(args.command, "analyze")
        self.assertEqual(args.models, ["band", "band+bb"])
        self.assertEqual(args.model_timeout_s, 120.0)
        self.assertFalse(args.effective_area_correction)
        self.assertEqual(args.effective_area_prior, "uniform")
        self.assertEqual(args.effective_area_sigma, 0.1)


    def test_collect_boundary_warnings_unwraps_astromodel_bound_parameters(self):
        from grb_project import bayesian_fit

        class _BoundParam:
            def __init__(self, v):
                self.value = v

        class _LogUniformMock:
            def __init__(self, lo, hi):
                self.lower_bound = _BoundParam(lo)
                self.upper_bound = _BoundParam(hi)

        class _MockParam:
            def __init__(self, value, prior):
                self.value = value
                self.prior = prior
                self.min_value = prior.lower_bound.value
                self.max_value = prior.upper_bound.value

        model = types.SimpleNamespace(
            free_parameters={
                "GRB.spectrum.main.Band.xp": _MockParam(100.02, _LogUniformMock(100.0, 2000.0)),
                "cons_b0": _MockParam(1.199, _LogUniformMock(0.8, 1.2)),
                "GRB.spectrum.main.Band.alpha": _MockParam(-0.6, _LogUniformMock(-1.5, 1.0)),
            }
        )
        # Re-test alpha with non-log prior
        model.free_parameters["GRB.spectrum.main.Band.alpha"].prior = types.SimpleNamespace(
            lower_bound=_BoundParam(-1.5),
            upper_bound=_BoundParam(1.0),
        )
        warnings_list = bayesian_fit._collect_boundary_warnings(
            model,
            {
                "GRB.spectrum.main.Band.xp_value": 100.02,
                "cons_b0_value": 1.199,
                "GRB.spectrum.main.Band.alpha_value": -0.6,
            },
        )
        self.assertEqual(len(warnings_list), 2)
        self.assertTrue(any("Band.xp=100@100(low)" in w for w in warnings_list))
        self.assertTrue(any("cons_b0=1.199@1.2(high)" in w for w in warnings_list))


    def test_parallel_worker_survives_slow_postprocess_after_sampling_done(self):
        import time as _time

        def _fake_fit(**kwargs):
            cb = kwargs.get("sampling_done_callback")
            if cb is not None:
                cb()
            _time.sleep(0.55)
            return {"model": kwargs["model_str"], "AIC": 123.0}

        orig_grace = os.environ.get("GRB_POSTPROCESS_GRACE_S")
        os.environ["GRB_POSTPROCESS_GRACE_S"] = "2.5"
        try:
            with mock.patch(
                "grb_project.bayesian_fit._run_bayesian_analysis_for_model",
                side_effect=_fake_fit,
            ):
                outcomes = project._run_parallel_model_jobs(
                    [{"model_str": "band"}],
                    max_workers=1,
                    timeout_s=0.35,
                )
        finally:
            if orig_grace is None:
                os.environ.pop("GRB_POSTPROCESS_GRACE_S", None)
            else:
                os.environ["GRB_POSTPROCESS_GRACE_S"] = orig_grace

        self.assertTrue(outcomes[0]["ok"], msg=outcomes[0])
        self.assertEqual(outcomes[0]["row"]["AIC"], 123.0)


if __name__ == "__main__":
    unittest.main()
