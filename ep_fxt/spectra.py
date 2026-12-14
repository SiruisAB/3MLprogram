"""Level-1 reprocessing and per-module OGIP products (FXTSoft 2, HEASoft)."""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
from astropy.io import fits

from . import ARCHIVES, MODULES, RA, DEC, load, save
from .events import audit, one, digest


def environment(*tools):
    missing = [t for t in tools if not shutil.which(t)]
    missing += [v for v in ('CALDB', 'CALDBCONFIG', 'CALDBALIAS', 'HEADAS') if not os.getenv(v)]
    if missing:
        raise RuntimeError('Initialize HEASoft, FXTSoft and CALDB first: ' + ', '.join(missing))
    return {k: os.environ[k] for k in ('CALDB','CALDBCONFIG','CALDBALIAS','HEADAS')}


def task(cwd, *args, script=''):
    with (cwd / 'tasks.log').open('a') as log:
        print(*args, file=log)
        print(script, file=log, flush=True)
        proc = subprocess.run(args, input=script, cwd=cwd, text=True, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    if proc.returncode:
        raise RuntimeError(f'{args[0]} failed: ' + (cwd / 'tasks.log').read_text(errors='replace')[-1800:])


def reduce(prepared, out):
    env = environment('fxtchain')
    if load(prepared / 'sha256.json') != ARCHIVES:
        raise ValueError('Unexpected archive inventory')
    paths = {}
    for obs in ARCHIVES:
        task(out, 'fxtchain', f'indir={prepared/obs}', f'outdir={obs}', 'exitstage=1', 'datatype=evt')
        for m in 'ab':
            key = f'{obs}_{m}'
            paths[key] = one(out / obs, f'**/fxt_{m}_{obs}_ff_01_po_cl_*.fits')
    audit(paths, out)
    save(out / 'environment.json', env)
    save(out / 'review.json', dict(background_masks=[], modules={
        k: dict(approved=False, exclude_met=[], sha256=digest(p)) for k,p in paths.items()}))


def remaining(gti, cuts):
    intervals = list(zip(gti['START'], gti['STOP']))
    for a,b in cuts:
        if not np.isfinite([a,b]).all() or b <= a or not any(a < hi and b > lo for lo,hi in intervals):
            raise ValueError(f'Invalid or redundant exclusion in FXT MET: {a}, {b}')
        intervals = [(l,r) for lo,hi in intervals for l,r in ((lo,min(hi,a)),(max(lo,b),hi)) if r > l]
    if not intervals:
        raise ValueError('No GTI remains')
    return np.array(intervals)


def select(d, event, *commands):
    lines = ['ep', 'set datadir .', f'read events ./{event}', 'yes', *commands, 'exit', 'no', '']
    task(d, 'xselect', script='\n'.join(lines))


def screen(d, path, cuts):
    if not cuts:
        shutil.copyfile(path, d / 'events.fits')
        return
    shutil.copyfile(path, d / 'input.fits')
    with fits.open(path) as h:
        g = h['GTI']
        intervals = remaining(g.data, cuts)
        filtered = fits.BinTableHDU.from_columns([fits.Column(name=k, format='D', unit='s', array=v)
                                                  for k,v in zip(('START','STOP'), intervals.T)], header=g.header)
        filtered.header.update(TSTART=intervals[0,0], TSTOP=intervals[-1,1], ONTIME=np.diff(intervals).sum())
        for field in ('EXPOSURE','LIVETIME'):
            if field in filtered.header:
                filtered.header[field] = filtered.header['ONTIME']
        filtered.writeto(d / 'keep.gti', checksum=True)
    select(d, 'input.fits', 'filter time file keep.gti', 'extract events copyall=yes', 'save events events.fits', 'no')
    actual = fits.getdata(d / 'events.fits', 'GTI')
    np.testing.assert_allclose(np.array([actual['START'],actual['STOP']]).T, intervals, atol=.001, rtol=0)


def products(d, mkf, masks):
    for name, region in [('src', f'circle({RA},{DEC},40")'), ('bg', f'annulus({RA},{DEC},90",210")')]:
        if name == 'bg':
            region += ''.join(f'\n-circle({lon},{lat},{radius}\")' for lon,lat,radius in masks)
        (d / f'{name}.reg').write_text('fk5\n' + region + '\n')
        select(d, 'events.fits', f'filter region {name}.reg', 'extract spectrum', f'save spectrum {name}.pha')
    select(d, 'events.fits', 'filter region src.reg', 'extract events copyall=yes', 'save events source.evt', 'no')
    task(d, 'fxtplotgrade', 'evtfile=source.evt', 'outfile=grade.png', 'show=no')
    if not (d / 'grade.png').stat().st_size:
        raise ValueError('Missing grade diagnostic')
    task(d, 'fxtexpogen', f'mkffile={mkf}', 'evtfile=events.fits', 'outfile=exp.fits')
    if fits.getheader(d / 'exp-without_vign.fits').get('VIGNAPP') is not False:
        raise ValueError('Need a non-vignetted exposure map for the point-source ARF')
    task(d, 'fxtarfgen', 'specfile=src.pha', 'expfile=exp-without_vign.fits', 'extend=0', 'psfcor=1', 'outfile=src.arf')
    task(d, 'fxtrmfgen', 'specfile=src.pha', 'outfile=src.rmf')
    task(d, 'grppha', 'infile=src.pha', 'outfile=group.pha',
         'comm=chkey BACKFILE bg.pha & chkey RESPFILE src.rmf & chkey ANCRFILE src.arf & group min 1 & exit')


def check_spectra(d, exposure):
    for f in ('group.pha','bg.pha'):
        with fits.open(d / f) as h:
            hdr = h['SPECTRUM'].header
            if (hdr.get('CHANTYPE','').strip() != 'PI' or not hdr.get('BACKSCAL',0) > 0
                    or not np.isclose(hdr['EXPOSURE'], exposure, rtol=.001) or not hdr.get('POISSERR')
                    or 'COUNTS' not in h['SPECTRUM'].columns.names):
                raise ValueError(f'{d}/{f}: expected Poisson PI counts, BACKSCAL and matching exposure')
    with fits.open(d / 'src.rmf') as h:
        if not len(h['EBOUNDS'].data) or not any('MATRIX' in ext.name for ext in h):
            raise ValueError('Invalid RMF')
    if not np.any(fits.getdata(d / 'src.arf', 'SPECRESP')['SPECRESP'] > 0):
        raise ValueError('Invalid ARF')


def extract(prepared, reduced, out, review):
    if not review:
        raise ValueError('Inspect field_100s.csv and images, then supply --review FILE')
    review_data = load(review)
    decisions, masks = review_data['modules'], review_data['background_masks']
    if set(decisions) != set(MODULES) or any(v['approved'] is not True for v in decisions.values()):
        raise ValueError('Review all six pointings, source/background regions and flare intervals')
    env = environment('xselect','fxtplotgrade','fxtexpogen','fxtarfgen','fxtrmfgen','grppha')
    if env != load(reduced / 'environment.json'):
        raise ValueError('Reduction and extraction environments differ')
    paths = {}
    for key, choice in decisions.items():
        obs, mod = key.split('_')
        path = one(reduced / obs, f'**/fxt_{mod}_{obs}_ff_01_po_cl_*.fits')
        if choice['sha256'] != digest(path):
            raise ValueError(f'{key}: stale review')
        d = out / key
        d.mkdir()
        screen(d, path, choice['exclude_met'])
        paths[key] = d / 'events.fits'
    stats = audit(paths, out, masks)
    for key in MODULES:
        products(out / key, one(prepared / key[:-2] / 'fxt/hk', '*_mkf_*'), masks)
        check_spectra(out / key, stats[key]['exposure_s'])
    save(out / 'review.json', review_data)
    save(out / 'environment.json', env)
