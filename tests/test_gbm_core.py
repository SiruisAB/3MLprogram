from __future__ import annotations

import unittest
from unittest.mock import Mock


class GbmCoreTests(unittest.TestCase):
    def test_gbm_energy_windows_ignore_excluded_channels_and_allow_empty_bins(self):
        from grb_project.gbm_core import _select_gbm_channels

        for det, intervals in [("n0", ("8-30", "40-900")), ("nb", ("8-30", "40-900")), ("b1", ("250-30000",))]:
            plugin = Mock(mask=[True, True, False], observed_counts=[0, 5, 37],
                          background_counts=[0, 4, 0], background_count_errors=[0, 1, 0])
            _select_gbm_channels(plugin, det, 20, 45)
            plugin.set_active_measurements.assert_called_once_with(*intervals)

    def test_invalid_active_background_reports_detector_interval_and_channel(self):
        from grb_project.gbm_core import InvalidGBMBackground, _select_gbm_channels

        for bkg, err in [(0, 0), (-2, 1), (1, 0), (1, -1), (float("nan"), 1), (1, float("inf"))]:
            with self.subTest(bkg=bkg, err=err):
                plugin = Mock(mask=[False, True], observed_counts=[0, 36],
                              background_counts=[0, bkg], background_count_errors=[0, err])
                with self.assertRaisesRegex(InvalidGBMBackground, r"n0 .*20, 45.*c1\("):
                    _select_gbm_channels(plugin, "n0", 20, 45)

    def test_normalize_background_interval_accepts_list_input(self) -> None:
        from grb_project.gbm_core import _normalize_background_interval

        self.assertEqual(
            _normalize_background_interval(["-20--10", "100-120"]),
            ("-20--10", "100-120"),
        )

    def test_normalize_background_interval_accepts_string_input(self) -> None:
        from grb_project.gbm_core import _normalize_background_interval

        self.assertEqual(
            _normalize_background_interval("-20--10,100-120"),
            ("-20--10", "100-120"),
        )

    def test_default_time_bins_keep_one_integrated_bin(self) -> None:
        from grb_project.gbm_core import _determine_time_bins

        edges, count, duration = _determine_time_bins(0.0, 100.0, None)

        self.assertEqual(edges.tolist(), [0.0, 100.0])
        self.assertEqual(count, 1)
        self.assertEqual(duration, 100.0)

    def test_explicit_fixed_time_bins_are_honored(self) -> None:
        from grb_project.gbm_core import _determine_time_bins

        edges, count, duration = _determine_time_bins(0.0, 8.0, 4)

        self.assertEqual(edges.tolist(), [0.0, 2.0, 4.0, 6.0, 8.0])
        self.assertEqual(count, 4)
        self.assertEqual(duration, 8.0)


if __name__ == "__main__":
    unittest.main()
