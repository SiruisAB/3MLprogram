from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from astropy.io import fits
from scipy.integrate import quad

from grb_project.ep_fxt import ARCHIVES, BN, MODULES, Z, events, prompt, spectra, xfit, load, save
from grb_project.pipeline import cli_main, parse_args


def test_opt_in_and_review_gates(tmp_path):
    assert parse_args(['ep-fxt','prepare']).stage == 'prepare'
    assert parse_args([]).command == 'analyze'
    for stage in ('fit','spectra'):
        with pytest.raises(ValueError, match='Review|Inspect'):
            cli_main(['ep-fxt',stage,'--root',str(tmp_path)])
        assert not (tmp_path / stage).exists()
    with pytest.raises(ValueError, match='nh-gal'):
        xfit.fit(None, None, np.nan)


def test_archive_hash_and_traversal(tmp_path, monkeypatch):
    obs = next(iter(ARCHIVES))
    f = tmp_path / (obs+'.tar.gz')
    with tarfile.open(f,'w:gz') as tar:
        item = tarfile.TarInfo(obs+'/../../escaped.fits')
        item.size = 4
        tar.addfile(item, io.BytesIO(b'data'))
    with pytest.raises(ValueError, match='SHA256'):
        events.unpack(obs,tmp_path,tmp_path/'out')
    monkeypatch.setitem(ARCHIVES,obs,events.digest(f))
    with pytest.raises(ValueError, match='escaped'):
        events.unpack(obs,tmp_path,tmp_path/'out')
    assert not (tmp_path/'escaped.fits').exists()


def test_observed_counts_and_conditional_tail():
    assert events.significance(24,224) == pytest.approx((3.64975442,.00017874639))
    assert events.significance(0,0) == (0,1)
    assert events.significance(2,55)[0] < 0
    assert 24 - events.AREA*224 == pytest.approx(14.04444444)


def test_remove_flare_across_gap():
    gti = {'START':[0,15], 'STOP':[10,25]}
    assert spectra.remaining(gti, [[5,18],[20,22]]).tolist() == [[0,5],[18,20],[22,25]]
    for cuts in ([[11,13]], [[5,1]], [[0,26]]):
        with pytest.raises(ValueError):
            spectra.remaining(gti, cuts)


@pytest.mark.parametrize('alpha',[0,1,1.0000001,2.7])
def test_gti_average(alpha):
    gti = [[.8,1.03],[1.3,1.4]]
    exact = sum(quad(lambda t:t**(-alpha),a,b)[0] for a,b in gti)/.33
    assert xfit.mean_decay(gti,alpha) == pytest.approx(exact)


def test_screen_shortens_gti_table(tmp_path,monkeypatch):
    gti = fits.BinTableHDU.from_columns([fits.Column(name=k,format='D',array=values)
        for k,values in [('START',[1,6,12]),('STOP',[4,9,16])]],name='GTI')
    source = tmp_path/'test.fits'
    gti.writeto(source)
    def select(d,event,*commands):
        assert 'filter time file keep.gti' in commands
        with fits.open(d/'keep.gti') as h:
            assert len(h['GTI'].data) == 1
            h.writeto(d/'events.fits')
    monkeypatch.setattr(spectra,'select',select)
    spectra.screen(tmp_path,source,[[0,10]])


def test_budget_propagates_paired_draws(tmp_path):
    np.savez(tmp_path/'Eiso.npz', **{'whole_'+m:[1e52] for m in prompt.MODELS})
    f = tmp_path/'external.csv'
    f.write_text('Ekin_iso_erg,theta_deg\n1e52,60\n')
    bands = prompt.budgets(tmp_path,f)
    assert bands['band']['efficiency'] == [.5]*3
    assert bands['comp']['total_true_erg'] == pytest.approx([1e52]*3)


def test_unbounded_profiles_are_not_flux_detections():
    p = SimpleNamespace(values=[-14], error=(-25,-13,'FFFTFFFFF'))
    model = MagicMock(return_value=p, startParIndex=9)
    xs = SimpleNamespace(AllModels=lambda group:model)
    row = xfit.profile(xs,2,6,True)
    assert row['parameter'] == 14 and row['bounds'] is None


def fake_data(d):
    spec = fits.BinTableHDU.from_columns([fits.Column(name='COUNTS',format='J',array=[3])], name='SPECTRUM')
    spec.header.update(CHANTYPE='PI', POISSERR=True, BACKSCAL=.1, EXPOSURE=100.)
    for name in ('group.pha','bg.pha'):
        spec.writeto(d/name)
    fits.HDUList([fits.PrimaryHDU(),fits.ImageHDU([1],name='EBOUNDS'),
                  fits.ImageHDU([1],name='MATRIX')]).writeto(d/'src.rmf')
    fits.BinTableHDU.from_columns([fits.Column(name='SPECRESP', format='E',array=[1.])],
                                 name='SPECRESP').writeto(d/'src.arf')


def test_six_spectra_paths_linking_and_joint(tmp_path,monkeypatch):
    root = tmp_path
    source = root/'spectra'
    source.mkdir()
    for k in MODULES:
        (source/k).mkdir()
        fake_data(source/k)
    save(source/'environment.json',{})
    save(source/'counts.json',dict(modules={k:dict(exposure_s=100,gti_days=[[i+1,i+1.1]]) for i,k in enumerate(MODULES)},
         aperture_qa={obs:dict(t_days=i+1) for i,obs in enumerate(ARCHIVES)}))
    xs = MagicMock()
    xs.AllData.nSpectra, xs.AllData.nGroups = 6,3
    xs.Fit.statistic, xs.Fit.dof = 20.,12
    def data(arg):
        if isinstance(arg,str):
            assert arg.split()[::2] == ['1:1','1:2','2:3','2:4','3:5','3:6']
            return
        key = MODULES[arg-1]
        h = fits.getheader(key+'.pha', 'SPECTRUM')
        assert all(Path(h[k]).is_file() for k in ['BACKFILE','RESPFILE','ANCRFILE'])
        return SimpleNamespace(dataGroup=(arg+1)//2, background=SimpleNamespace(fileName=h['BACKFILE']),
                               response=SimpleNamespace(rmf=h['RESPFILE'],arf=h['ANCRFILE']))
    xs.AllData.side_effect = data
    models = {}
    def model(expr,setPars):
        n = len(setPars)
        for g in [1,2,3]:
            parameters = {i: MagicMock(link='', values=[float(v.split()[0])]) for i,v in enumerate(setPars,1)}
            for param in parameters.values():
                param.error = (param.values[0]-.1,param.values[0]+.1,'FFFFFFFFF')
            models[g] = MagicMock(startParIndex=(g-1)*n+1, nParameters=n, side_effect=parameters.__getitem__)
    xs.Model.side_effect = model
    xs.AllModels.side_effect = models.__getitem__
    monkeypatch.setitem(sys.modules,'xspec',xs)
    # Emulate the XSPEC string setter for unlinked cflux parameters.
    def perform():
        for m in models.values():
            for i in range(1,m.nParameters+1):
                if isinstance(m(i).values,str):
                    m(i).values = [float(m(i).values.split()[0])]
    xs.Fit.perform.side_effect = perform
    cli_main(['ep-fxt','fit','--grades-checked','--root',str(root),'--nh-gal','.01'])
    assert models[3](7).link == 'p7'
    fn = xs.AllModels.addPyMod.call_args.args[0]
    y = [0.]
    fn([.5,10],[1.],y,[],6)
    assert y[0] == pytest.approx(np.log(6.1/6)/.1)
    report = load(root/'fit/fit.json')
    assert [v['parameter'] for v in report['unabsorbed']['flux'].values()] == [6,14,22]
    assert [v['parameter'] for v in report['absorbed']['flux'].values()] == [3,11,19]
    (root/'prompt').mkdir()
    rows = {f'{ep}_{m}':dict(window_s=window,log_evidence=i, Eiso_erg=[1e51,2e51,3e51],
            Ep_z_keV_conditional=[100,200,300],peak_fraction=.99)
            for ep,window in prompt.WINDOWS.items() for i,m in enumerate(prompt.MODELS)}
    save(root/'prompt/prompt.json',dict(bnname=BN,z=Z,models=rows))
    cli_main(['ep-fxt','joint','--root',str(root)])
    report = load(root/'joint/joint.json')
    assert report['beta_X'] == 1 and report['evidence_order']['whole'][0] == 'pl'
    assert 'budgets' not in report and (root/'joint/joint.png').stat().st_size > 0
    with pytest.raises(FileExistsError):
        cli_main(['ep-fxt','joint','--root',str(root)])


def test_background_holes_are_shared_and_area_corrected():
    from grb_project.ep_fxt import RA, DEC
    circle = [RA,DEC-150/3600,30]
    assert events.area_ratio([circle]) == pytest.approx(1600/35100)
    with pytest.raises(ValueError,match='disjoint'):
        events.area_ratio([circle,circle])
    with pytest.raises(ValueError,match='annulus'):
        events.area_ratio([[RA,DEC,10]])


def test_bad_ogip_exposure_blocks_fitting(tmp_path):
    fake_data(tmp_path)
    with pytest.raises(ValueError,match='exposure'):
        spectra.check_spectra(tmp_path,500)
