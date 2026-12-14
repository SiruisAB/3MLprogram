"""Archive inventory, GTI-aware flare light curves and uncalibrated aperture QA."""
from __future__ import annotations

import csv
import hashlib
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.special import xlogy
from scipy.stats import binom

from . import ARCHIVES, RA, DEC, T0, MODULES, save

AREA = 40**2 / (210**2 - 90**2)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            sha.update(chunk)
    return sha.hexdigest()


def unpack(obs, cache, out):
    path = cache / f'{obs}.tar.gz'
    if not path.exists():
        url = f'https://www.nhepsdc.cn/ep/api/ep/download/{obs}'
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            part = Path(tmp.name)
        try:
            with urlopen(url, timeout=120) as response, part.open('wb') as dst:
                shutil.copyfileobj(response, dst)
            if digest(part) != ARCHIVES[obs]:
                raise ValueError(f'{obs}: incomplete download or changed SHA256')
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    elif digest(path) != ARCHIVES[obs]:
        raise ValueError(f'{path}: unexpected SHA256; check release')
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.suffix != '.fits':
                continue
            if name.parts[:1] != (obs,) or '..' in name.parts or any(x in member.name for x in ('\\', ':')):
                raise ValueError(member.name)
            target = out.joinpath(*name.parts)
            target.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(member) as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    for pattern in ('fxt/hk/*_mkf_*', 'fxt/hk/*_hk_*', 'auxil/*_att_*', 'auxil/*_orb_*',
                    'fxt/event/fxt_a_*_uf_evt_*', 'fxt/event/fxt_b_*_uf_evt_*'):
        one(out / obs, pattern)


def one(directory, pattern):
    files = list(directory.glob(pattern))
    if len(files) != 1:
        raise ValueError(f'Expected exactly one {directory}/{pattern}, got {len(files)}')
    return files[0]


def prepare(out, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for obs in ARCHIVES:
        unpack(obs, cache, out)
    paths = {k: one(out / k[:-2] / 'fxt/products', f'fxt_{k[-1]}_*_po_cl_*.fits') for k in MODULES}
    save(out / 'sha256.json', ARCHIVES)
    audit(paths, out)


def significance(on, off, area=AREA):
    total = on + off
    if not total:
        return 0., 1.
    p = area / (1 + area)
    dev = 2 * (xlogy(on, on/(total*p)) + xlogy(off, off/(total*(1-p))))
    return np.sign(on - area*off)*np.sqrt(max(dev, 0.)), binom.sf(on-1, total, p)


def area_ratio(masks):
    # Restrict holes to disjoint circles wholly inside the background annulus.
    holes = []
    for ra,dec,r in masks:
        center = SkyCoord(ra, dec, unit='deg')
        radius = center.separation(SkyCoord(RA, DEC, unit='deg')).arcsec
        if (not 0 < r <= min(radius-90, 210-radius) or not np.isfinite(radius)
                or any(center.separation(c).arcsec <= r+s for c,s in holes)):
            raise ValueError('Background masks must be disjoint and inside the annulus')
        holes.append((center,r))
    return 40**2 / (210**2 - 90**2 - sum(r**2 for _,r in holes))


def measure(path, key, writer, ax, masks):
    obs = key[:-2]
    with fits.open(path, memmap=False) as h:
        hdr, e, g = h['EVENTS'].header, h['EVENTS'].data, h['GTI'].data
        a, b = g['START'], g['STOP']
        if (str(hdr['OBS_ID']) != obs or not len(a) or not np.all(b > a) or not np.all(a[1:] >= b[:-1])
                or not np.isclose((b-a).sum(), hdr['EXPOSURE'], atol=.1, rtol=0)):
            raise ValueError(f'{path}: check observation, GTI and livetime')
        ref = Time(hdr['MJDREFI'], hdr['MJDREFF'], format='mjd', scale=hdr['TIMESYS'].lower())
        offset = (ref - Time(T0, scale='utc')).sec + float(hdr.get('TIMEZERO', 0))
        if a[0] + offset <= 0:
            raise ValueError('Invalid afterglow times')
        times = e['TIME']
        eng = e['ENG']  # FXT event energy in keV, not a fixed-width PI channel.
        band = (eng >= .5) & (eng <= 10.)
        inside = np.zeros(len(e), dtype=bool)
        for start, stop in zip(a, b):
            valid = (times >= start) & (times <= stop)
            inside |= valid
            edges = np.append(np.arange(start, stop, 100.), stop)
            hist, _ = np.histogram(times[valid & band], bins=edges)
            for lo, hi, n in zip(edges, edges[1:], hist):
                writer.writerow([key, path.name, lo, hi, hi-lo, n, n/(hi-lo)])
        if not inside.all():
            raise ValueError(f'{path}: events outside GTI')
        sky = WCS(naxis=2)
        indices = [e.names.index(c)+1 for c in ('X','Y')]
        for field, keyword in [('crpix','TCRPX'),('crval','TCRVL'),('cdelt','TCDLT'),('ctype','TCTYP')]:
            setattr(sky.wcs, field, [hdr[f'{keyword}{i}'] for i in indices])
        ra, dec = sky.all_pix2world(e['X'], e['Y'], 1)
        coords = SkyCoord(ra, dec, unit='deg')
        dist = coords.separation(SkyCoord(RA, DEC, unit='deg')).arcsec
        src, bg = band & (dist <= 40), band & (dist >= 90) & (dist <= 210)
        from matplotlib.patches import Circle
        x, y = sky.all_world2pix(RA, DEC, 1)
        dx, dy = (e['X'][band]-x)*abs(sky.wcs.cdelt[0])*3600, (e['Y'][band]-y)*abs(sky.wcs.cdelt[1])*3600
        ax.hist2d(dx, dy, bins=60, range=[[-300,300],[-300,300]], cmap='inferno', vmax=3)
        for radius in [40,90,210]:
            ax.add_patch(Circle((0,0), radius, fill=False, color='cyan', lw=.7))
        for lon, lat, r in masks:
            bg &= coords.separation(SkyCoord(lon,lat,unit='deg')).arcsec > r
            u,v = sky.all_world2pix(lon,lat,1)
            pos = (u-x)*abs(sky.wcs.cdelt[0])*3600, (v-y)*abs(sky.wcs.cdelt[1])*3600
            ax.add_patch(Circle(pos, r, fill=False, color='lime'))
        ax.set(aspect='equal', title=key, xlabel='West (arcsec)', ylabel='North (arcsec)')
        return dict(exposure_s=float(hdr['EXPOSURE']), gti_days=((np.array([a,b]).T+offset)/86400).tolist(),
                    on=int(src.sum()), off=int(bg.sum()), soft_on=int((src & (eng < 2)).sum()),
                    soft_off=int((bg & (eng < 2)).sum()))


def audit(paths, out, masks=()):
    ratio = area_ratio(masks)
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11,8), constrained_layout=True)
    axes = fig.subplots(2,3).T.ravel()
    with (out / 'field_100s.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['obs_module','events','start_met','stop_met','live_s','counts','rate_per_s'])
        modules = {k: measure(paths[k], k, writer, ax, masks) for k,ax in zip(MODULES,axes)}
    fig.savefig(out/'regions.png', dpi=140)
    combined = {}
    for obs in ARCHIVES:
        pair = [modules[f'{obs}_{m}'] for m in 'ab']
        on, off = [sum(row[key] for row in pair) for key in ('on','off')]
        lm, p = significance(on, off, ratio)
        lo, hi = np.vstack([row['gti_days'] for row in pair]).T
        combined[obs] = dict(on=on, off=off, area_ratio=ratio, net=on-ratio*off, li_ma=lm, local_p=p,
                             t_days=np.average((hi+lo)/2, weights=hi-lo))
        print(f'{obs} QA only: on={on} off={off} Li-Ma={lm:.3f} local p={p:.4g}')
    save(out / 'counts.json', {'modules': modules, 'aperture_qa': combined})
    return modules
