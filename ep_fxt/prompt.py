"""Separate prompt and afterglow epochs; never treat them as one simultaneous SED."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from scipy.integrate import trapezoid

from . import ARCHIVES, BN, NAME, RA, DEC, Z, load, save

WINDOWS = {'ep1': (-.256, 1.28), 'ep2': (1.28, 64.961), 'whole': (-.256, 64.961)}
MODELS = ('band','comp','pl')


def run(dest, gbm_dir):
    from ..config import GRBRunOverrides
    from ..pipeline import main
    from ..session import session
    from ..special_bursts import upsert_special_burst_config
    from ..gbm_detector_selection import select_gbm_detectors
    from ..modelbuild import build_model

    data = Path(gbm_dir or session.data_dir).resolve()
    detectors, *_ = select_gbm_detectors(str(data / BN))
    if not any(k.startswith('n') for k in detectors):
        raise ValueError('No usable GBM NaI detector selected')
    dest.mkdir()
    start, stop = WINDOWS['whole']
    spec = dest / 'segments.yaml'
    upsert_special_burst_config(spec, name=NAME, bnname=BN, active_interval=f'{start}-{stop}',
        background_interval='-50--10,110-160',
        time_segments=[dict(name=k, start=a, stop=b) for k,(a,b) in WINDOWS.items()])
    catalog = dest / 'catalog.xlsx'
    pd.DataFrame([dict(trigger_name=BN, bnname=BN, gcn_name=NAME, ra=RA, dec=DEC,
                       t90_start=start, t90=stop-start, trigger_met=752515569.657898)]).to_excel(
                           catalog, sheet_name='fermigbrst', index=False)
    session.catalog_xls, session.data_dir = str(catalog), str(data)
    opts = GRBRunOverrides(models=MODELS, special_yaml=str(spec), effective_area_correction=True,
                           plot_joint_lightcurve=False, t0=start, t1=stop)
    rows = main(target_grbs=[BN], analysis_mode='gbm', result_root=str(dest), run_overrides=opts)
    if 'segment_tag' not in rows or len(rows) != len(WINDOWS)*len(MODELS):
        raise RuntimeError('Incomplete GBM results: see summary_results.csv')
    summary, energies = {}, {}
    for episode,(a,b) in WINDOWS.items():
        for model in MODELS:
            selected = rows[(rows.segment_tag == episode) & (rows.model == model)]
            if len(selected) != 1 or selected.iloc[0].analysis_status != 'completed':
                raise RuntimeError(f'{episode}/{model}: incomplete fit; see GBM summary')
            row = selected.iloc[0]
            if (row.bin_start_time,row.bin_end_time) != (a,b) or set(row.detectors.split(',')) != set(detectors):
                raise ValueError(f'{episode}/{model}: inconsistent time or missing detector')
            key = f'{episode}_{model}'
            with np.load(Path(row.reproducibility_dir) / 'posterior_samples.npz') as posterior:
                energies[key], peak = energetics(build_model(model), posterior, b-a)
            summary[key] = dict(window_s=[a,b], detectors=row.detectors, reference=row.effective_area_reference,
                factors=row.effective_area_factors, warnings=row.boundary_warnings,
                log_evidence=float(row.log_marginal_likelihood), Eiso_erg=quantiles(energies[key]),
                peak_fraction=len(peak)/len(energies[key]), Ep_z_keV_conditional=quantiles(peak) if peak else None)
    np.savez_compressed(dest / 'Eiso.npz', **energies)
    save(dest / 'prompt.json', dict(bnname=BN, z=Z, models=summary,
         sampler=os.getenv('GRB_SAMPLER','dynesty_nested'), nlive=int(os.getenv('GRB_NLIVE_POINTS','700')),
         dlogz=float(os.getenv('GRB_DLOGZ','0.1')), reference_prior=os.getenv('GRB_REFERENCE_FLUX_PRIOR','0')))


def quantiles(values):
    return np.quantile(values, [.16,.5,.84]).tolist()


def energetics(shape, posterior, duration):
    # Evaluate the project's parameterization, including its pivot/reference-flux prior.
    names = list(posterior['parameter_names'])
    samples = posterior['samples']
    if samples.ndim != 2 or samples.shape[0] != len(names) or samples.shape[1] == 0:
        raise ValueError('Missing or malformed 3ML posterior')
    indices = {k: names.index(f'GRB.spectrum.main.{shape.name}.{k}') for k in shape.free_parameters}
    grid = np.geomspace(1., 1e4, 1025) / (1+Z)
    distance = FlatLambdaCDM(H0=70, Om0=.3).luminosity_distance(Z).to_value('cm')
    factor = duration * 4*np.pi*distance**2 * 1.602176634e-9 / (1+Z)
    energy, peak = [], []
    for sample in samples.T:
        for k,i in indices.items():
            shape.free_parameters[k].value = float(sample[i])
        energy.append(factor * trapezoid(grid * shape(grid), grid))
        if 'xp' in indices and shape.alpha.value > -2 and shape.beta.value < -2:
            peak.append(shape.xp.value * (1+Z))
        elif 'xc' in indices and shape.index.value > -2:
            peak.append((2+shape.index.value)*shape.xc.value*(1+Z))
    if not np.isfinite(energy).all() or min(energy) <= 0:
        raise ValueError('Invalid posterior energy integral')
    return np.array(energy), peak


def budgets(prompt_dir, sample_file):
    """Preserve paired afterglow draws, independent of prompt posterior draws."""
    external = pd.read_csv(sample_file)[['Ekin_iso_erg','theta_deg']].to_numpy(dtype=float)
    if (not len(external) or not np.isfinite(external).all() or (external <= 0).any()
            or (external[:,1] > 90).any()):
        raise ValueError('Expected positive kinetic energies and 0 < theta_deg <= 90')
    rng = np.random.default_rng(241105)
    result = {}
    with np.load(prompt_dir / 'Eiso.npz') as samples:
        for model in MODELS:
            draws = samples['whole_'+model]
            count = max(len(draws), len(external))
            gamma = rng.choice(draws, count)
            kinetic, theta = external[rng.integers(len(external), size=count)].T
            beam = 2*np.sin(np.deg2rad(theta)/2)**2
            result[model] = dict(efficiency=quantiles(gamma/(gamma+kinetic)),
                gamma_true_erg=quantiles(gamma*beam), kinetic_true_erg=quantiles(kinetic*beam),
                total_true_erg=quantiles((gamma+kinetic)*beam))
    return result


def joint(root, out, sample_file):
    prompt = load(root/'prompt/prompt.json')
    fxt = load(root/'fit/fit.json')
    if (prompt['bnname'] != BN or prompt['z'] != Z or fxt['z'] != Z or fxt['band_keV'] != [.5,10]
            or set(fxt['times_days']) != set(ARCHIVES)):
        raise ValueError('Mismatched target, redshift, band or epochs')
    rank = {}
    for ep, window in WINDOWS.items():
        rows = {m:prompt['models'][f'{ep}_{m}'] for m in MODELS}
        if any(tuple(r['window_s']) != window or not np.isfinite(r['log_evidence']) for r in rows.values()):
            raise ValueError(f'Invalid interval or evidence: {ep}')
        rank[ep] = sorted(rows, key=lambda m: rows[m]['log_evidence'], reverse=True)
    alpha, gamma = (fxt['decay'][k] for k in ('alpha','gamma'))
    if not alpha['bounds'] or not gamma['bounds']:
        raise ValueError('Decay or spectral slope unconstrained; inspect fit/fit.json, no closure inference')
    beta = gamma['value']-1
    predictions = dict(pre_ISM_below_cooling=1.5*beta, pre_above_cooling=(3*beta-1)/2,
                       spreading_jet_above_cooling=2*beta, spreading_jet_below_cooling=2*beta+1)
    result = dict(prompt=prompt, afterglow=fxt, evidence_order=rank, beta_X=beta,
                  beta_X_bounds=[x-1 for x in gamma['bounds']], closure_alpha_predictions=predictions)
    if sample_file:
        from .events import digest
        result.update(external_draws_sha256=digest(sample_file), budgets=budgets(root/'prompt',sample_file))
    save(out/'joint.json', result)
    plot(out, fxt, prompt['models'])


def plot(out, fxt, models):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 5), constrained_layout=True)
    left, right = fig.subplots(1,2)
    times = list(fxt['times_days'].values())
    for obs in ARCHIVES:
        row = fxt['unabsorbed']['flux'][obs]
        if row['bounds']:
            y = row['value']
            left.errorbar(fxt['times_days'][obs], y, yerr=np.abs(np.array(row['bounds'])[:,None]-y), fmt='o', label=obs)
    grid = np.geomspace(min(times)*.9, max(times)*1.1, 100)
    slope = fxt['decay']['alpha']['value']
    left.loglog(grid, fxt['decay']['unabsorbed_day1']['value']*grid**(-slope), label=f'GTI fit: alpha={slope:.2f}')
    left.set(xlabel='Days since trigger', ylabel='Unabsorbed 0.5–10 keV flux (erg cm$^{-2}$ s$^{-1}$)',
             title='EP-FXT (unconstrained points omitted)')
    left.legend()
    for name,row in models.items():
        if not row['Ep_z_keV_conditional']:
            continue
        x, y = np.array(row['Eiso_erg']), np.array(row['Ep_z_keV_conditional'])
        right.errorbar(x[1], y[1], xerr=np.abs(x[[0,2],None]-x[1]), yerr=np.abs(y[[0,2],None]-y[1]),
                       fmt='o', label=f"{name}: {row['peak_fraction']:.0%}")
    right.set(xscale='log', yscale='log', xlabel='Isotropic energy (erg)', ylabel='Rest-frame peak (keV)',
              title='GBM (conditional peak; valid fraction)')
    if right.has_data():
        right.legend(fontsize=8)
    fig.savefig(out/'joint.png', dpi=180)
