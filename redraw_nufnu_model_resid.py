#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从已保存的 fit 结果重绘 “nF 模型 + 前向折叠残差” 图，**无需重新拟合**。"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt

from .publication_style import save_publication_figure
from . import nufnu_model_resid as nfr


def _read_model_curve(path):
    labels = None
    with open(path, "r", encoding="utf-8") as fh:
        m = re.search(r"labels_json:\s*(\[.*\])", fh.readline())
        if m:
            labels = json.loads(m.group(1))
    data = np.loadtxt(path, comments="#", delimiter=",")
    energy = data[:, 0]
    curves = [data[:, 1 + i] for i in range(data.shape[1] - 1)]
    if labels is None:
        labels = ["total"] + ["comp%d" % i for i in range(1, len(curves))]
    labels = [labels[0]] + [nfr.TOP_LABELS.get(lab, lab) for lab in labels[1:]]
    return energy, labels, curves


def _parse_args(argv):
    ap = argparse.ArgumentParser(description="Redraw nF model+residual figure from saved results")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--bin-tag", required=True, help="例如 0.38-1.44")
    ap.add_argument("--out", default=None)
    ap.add_argument("--top-labels", default=None, help="JSON，覆盖顶面板图例")
    ap.add_argument("--resid-labels", default=None, help="JSON，覆盖底面板图例")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    model_dir = args.model_dir.rstrip("/")
    bin_tag = args.bin_tag

    if args.top_labels:
        nfr.TOP_LABELS.update(json.loads(args.top_labels))
    if args.resid_labels:
        nfr.RESID_LABELS.update(json.loads(args.resid_labels))

    mc_glob = sorted(glob.glob(os.path.join(model_dir, "fluxdata", "*_model_curve_%s.txt" % bin_tag)))
    if not mc_glob:
        print("ERROR: 找不到 model_curve:", os.path.join(model_dir, "fluxdata", "*_model_curve_%s.txt" % bin_tag))
        return 2
    mc_path = mc_glob[0]
    model = os.path.basename(mc_path)[: -(len("_model_curve_%s.txt" % bin_tag))]
    energy, labels, curves = _read_model_curve(mc_path)

    rep_dir = os.path.join(model_dir, "reproducibility", bin_tag)
    series = nfr.read_folded_residuals(os.path.join(rep_dir, "folded_counts_plot.json"))

    fp_path = os.path.join(rep_dir, "fit_parameters.json")
    with open(fp_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh) if os.path.exists(fp_path) else {}
    bnname = meta.get("bnname", "bnUNKNOWN")
    b0, b1 = meta.get("bin_start_s"), meta.get("bin_end_s")
    has_lat = "lat" in str(meta.get("analysis_mode", "gbm+lat")).lower() and any(d == "LAT" for d, *_ in series)
    emax = float(meta.get("energy_max_keV", 1e8 if has_lat else 4e4))

    fig, ax_top, ax_bot = nfr.build_nufnu_figure(energy, labels, curves, series, has_lat, emax, model_str=model, bnname=bnname,
                                                 bin_start=b0, bin_end=b1)

    suffix = "gbm_lat" if has_lat else "gbm"
    if args.out:
        out = args.out
    else:
        tag = "%s-%s" % (b0 if b0 is not None else "na", b1 if b1 is not None else "na")
        out = os.path.join(model_dir, "bs_%s_%s_%s_nufnu_model_resid_%s_redraw.pdf" % (bnname, model, suffix, tag))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_publication_figure(fig, out)
    try:
        fig.savefig(os.path.splitext(out)[0] + ".png", dpi=240, bbox_inches="tight")
    except Exception:
        pass
    plt.close(fig)
    print("已重绘:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())