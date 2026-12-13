"""Compatibility checks for the analysis entry points and saved products."""

import json

import pandas as pd
import pytest

from grb_project.config import GRBProjectConfig, GRBRunOverrides, run_overrides_from_config
from grb_project.project import GRBProject
from grb_project.pulse_slicing import merge_intervals, parse_intervals
from grb_project.special_bursts import parse_bti_intervals
from grb_project.summary_export import _export_grb_additional_formats


def test_config_fields_remain_bidirectional_and_keep_falsy_overrides():
    config = GRBProjectConfig(t0=1.0, parallel_models=False)
    project = GRBProject(config)
    project.t0 = 0.0
    config.dec = -12.5
    assert config.t0 == 0.0
    assert project.dec == -12.5
    overrides = run_overrides_from_config(config)
    assert overrides.t0 == 0.0
    assert overrides.parallel_models is False
    assert GRBRunOverrides().is_empty()
    assert not GRBRunOverrides(plot_joint_lightcurve=False).is_empty()


def test_pulse_and_registry_intervals_agree_with_negative_and_touching_windows():
    text = "-7--3, 2-3, -3-0, 1-2, 5-5"
    assert merge_intervals(parse_intervals(text)) == [(-7.0, 0.0), (1.0, 3.0)]
    registry = [text, {"tstart": 3.0, "tstop": 4.0}, [6, 8], {"start": 8, "stop": 9}]
    assert parse_bti_intervals(registry) == [(-7.0, 0.0), (1.0, 4.0), (6.0, 9.0)]


@pytest.mark.parametrize("model, columns", [("band", 9), ("band+pl", 10)])
def test_summary_table_and_nested_export_preserve_time_and_model_fields(tmp_path, model, columns):
    row = dict(grb_name="GRBtest", bnname="bn123", model=model, bin_start_time=0.0, bin_end_time=1.5)
    row.update({"GRB.spectrum.main.Band.alpha_value": -1.2, "GRB.spectrum.main.Band.alpha_error": 0.13,
                "GRB.spectrum.main.composite.index_2_value": -2.7, "cons_n3_value": 1.0})
    _export_grb_additional_formats(pd.DataFrame([row]), "", str(tmp_path))
    compact = json.loads(next(tmp_path.glob("*_nested_compact.json")).read_text(encoding="utf-8"))
    time_bin = compact["GRBtest"]["bins"]["bn123_bin_0.00_1.50"]
    assert time_bin["meta"]["bin_end_time"] == 1.5
    assert "cons_n3_value" not in time_bin[model]
    tex = next(tmp_path.glob("*_table.tex")).read_text(encoding="utf-8")
    assert rf"\tablecolumns{{{columns}}}" in tex
    assert r"-1.20 $\pm$ 0.13" in tex
    assert ("-2.70" in tex) == (model == "band+pl")
