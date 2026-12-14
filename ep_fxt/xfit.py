"""PyXspec W fits: three independent epoch fluxes and a GTI-integrated decay."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits

from . import ARCHIVES, MODULES, Z, load, save
from .events import digest
from .spectra import check_spectra


def mean_decay(gti_days, alpha):
    """Exposure average of (t/day)^-alpha. Stable at alpha=1."""
    lo, hi = np.asarray(gti_days, dtype=float).T
    if not len(lo) or not np.all((hi > lo) & (lo > 0)):
        raise ValueError('Invalid post-trigger GTI')
    p = 1. - alpha
    span = np.log(hi/lo)
    area = span if p == 0 else lo**p * np.expm1(p*span) / p
    return float(area.sum()/(hi-lo).sum())


def register_decay(xs, modules):
    intervals = [modules[k]['gti_days'] for k in MODULES]

    def gtidecay(energies, params, flux, errors, spectrum):
        factor = mean_decay(intervals[spectrum-1], params[0])
        for i in range(len(energies)-1):
            flux[i] = factor

    xs.AllModels.addPyMod(gtidecay, ('alpha "" 2 -5 -5 10 10 .01',), 'mul', spectrumDependent=True)


def dataset(spectra, work, modules):
    # XSPEC resolves relative OGIP references from the launch directory. Stage flat names.
    commands, hashes = [], {}
    for i,k in enumerate(MODULES):
        d = spectra / k
        check_spectra(d, modules[k]['exposure_s'])
        pha = work / f'{k}.pha'
        shutil.copyfile(d / 'group.pha', pha)
        with fits.open(pha, mode='update', memmap=False) as h:
            for keyword,name in [('BACKFILE','bg.pha'),('ANCRFILE','src.arf'),('RESPFILE','src.rmf')]:
                target = work / f'{k}_{name}'
                target.symlink_to((d / name).resolve())
                h['SPECTRUM'].header[keyword] = target.name
                hashes[target.name] = digest(target)
        hashes[pha.name] = digest(d / 'group.pha')
        commands.append(f'{i//2+1}:{i+1} {pha.name}')
    return ' '.join(commands), hashes


def configure(xs, mode, nh):
    # A and B share a data group. All groups share Gamma, host NH, fixed z and Galactic NH.
    absorption = [f'{nh} -1', '.5 .02 0 0 100 100', f'{Z} -1']
    band = ['.5 -1', '10 -1', '-13 .02 -25 -25 -6 -6']
    if mode == 'absorbed':
        expr, params, flux_id = 'cflux*tbabs*ztbabs', band+absorption, 3
    else:
        expr, params, flux_id = 'tbabs*ztbabs*cflux', absorption+band, 6
    if mode == 'decay':
        expr, params, flux_id = 'gtidecay*'+expr, ['2 .02']+params, 7
    xs.AllModels.clear()
    xs.Model(expr+'*powerlaw', setPars=params+['2 .02 .1 .1 6 6', '1 -1'])
    for group in (2,3):
        model = xs.AllModels(group)
        for i in range(1,model.nParameters+1):
            param = model(i)
            if mode != 'decay' and i == flux_id:
                param.untie()
                param.values = band[-1]
                param.frozen = False
            elif not param.link:
                param.link = f'p{i}'
    return flux_id


def profile(xs, group, local_id, logflux=False):
    model = xs.AllModels(group)
    param = model(local_id)
    number = model.startParIndex + local_id - 1
    low, high, flags = param.error
    value = param.values[0]
    valid = (flags == 'FFFFFFFFF' and np.isfinite([low,high]).all() and low < value < high)
    convert = (lambda x: 10.**x) if logflux else float
    return dict(value=convert(value), bounds=[convert(low),convert(high)] if valid else None,
                parameter=number, status=flags if valid else f'unconstrained:{flags}')


def solve(xs, mode, nh):
    fid = configure(xs, mode, nh)
    xs.Fit.perform()
    previous = xs.Fit.statistic
    xs.Fit.perform()
    best = xs.Fit.statistic
    if not np.isfinite(best) or abs(previous-best) > .05 or xs.Fit.dof <= 0:
        raise RuntimeError(f'Unstable {mode} fit')
    groups = [1] if mode == 'decay' else [1,2,3]
    flux_ids = [xs.AllModels(g).startParIndex+fid-1 for g in groups]
    gamma_id = xs.AllModels(1).nParameters-1
    host_id = {'decay':3, 'unabsorbed':2, 'absorbed':5}[mode]
    ids = [host_id, gamma_id] + flux_ids + ([1] if mode == 'decay' else [])
    xs.Fit.error('maximum 1000000 1.0 ' + ' '.join(map(str,ids)))
    if abs(xs.Fit.statistic-best) > .05:
        raise RuntimeError('Profile search changed the best fit; refit before exporting')
    result = dict(W=xs.Fit.statistic, dof=xs.Fit.dof, gamma=profile(xs,1,gamma_id),
                  nh_host=profile(xs,1,host_id))
    if mode == 'decay':
        result.update(alpha=profile(xs,1,1), unabsorbed_day1=profile(xs,1,fid,True))
    else:
        result['flux'] = {obs:profile(xs,g,fid,True) for g,obs in enumerate(ARCHIVES,1)}
    return result


def fit(spectra, out, nh):
    if nh is None or not np.isfinite(nh) or nh < 0:
        raise ValueError('Specify a verified --nh-gal in 10^22 cm^-2')
    import xspec as xs
    counts = load(spectra / 'counts.json')
    old = Path.cwd()
    with TemporaryDirectory(dir=out) as tmp:
        command, hashes = dataset(spectra, Path(tmp), counts['modules'])
        xs.Xset.openLog(str(out / 'xspec.log'))
        try:
            os.chdir(tmp)
            xs.AllData.clear()
            xs.Xset.abund, xs.Xset.xsect = 'wilm','vern'
            xs.Fit.query, xs.Fit.nIterations, xs.Fit.statMethod = 'yes',1000,'cstat'
            xs.AllData(command)
            if xs.AllData.nSpectra != 6 or xs.AllData.nGroups != 3:
                raise ValueError('Expected six spectra in three groups')
            for i,k in enumerate(MODULES,1):
                spec = xs.AllData(i)
                if (spec.dataGroup != (i+1)//2 or Path(spec.background.fileName).name != k+'_bg.pha'
                        or Path(spec.response.rmf).name != k+'_src.rmf' or Path(spec.response.arf).name != k+'_src.arf'):
                    raise ValueError(f'{k}: missing or mismatched background or response')
            xs.AllData.ignore('bad')
            xs.AllData.ignore('**-0.5 10.0-**')
            register_decay(xs, counts['modules'])
            results = {mode:solve(xs, mode, nh) for mode in ('unabsorbed','absorbed','decay')}
            if abs(results['unabsorbed']['W']-results['absorbed']['W']) > .1:
                raise RuntimeError('cflux reparameterizations disagree; inspect convergence')
        finally:
            xs.AllData.clear()
            xs.Xset.closeLog()
            os.chdir(old)
    save(out/'fit.json', dict(z=Z, nh_gal=nh, calibration=load(spectra/'environment.json'),
        band_keV=[.5,10], inputs=hashes, delta_W=1, times_days={k:v['t_days'] for k,v in counts['aperture_qa'].items()},
        **results))
