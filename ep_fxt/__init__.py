"""Opt-in, staged GRB 241105A analysis. No mission software imported by default."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

BN = 'bn241105671'
NAME = 'GRB241105A'
Z = 2.681
RA, DEC = 66.2458344, -49.7525826
T0 = '2024-11-05T16:06:04.657898'
# NHEPSDC GRB 241105A snapshot, ordered by obsStart. Fail closed on archive changes.
ARCHIVES = {
    '08500000183': '4179c959d085de0c8e02307e81064abdfb9559669bf4a28d1ca48e7d4f758dfa',
    '06800000212': '0d2666c1914470bfd9c09a73ac15147822c7ec01fe62f38d9b2c958c98d9372b',
    '06800000216': '8522b9387b02457d5e05f29495fca4a7b745705c1af4b6e54e3c11fd4aec45fe',
}
MODULES = tuple(f'{obs}_{m}' for obs in ARCHIVES for m in 'ab')


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def add_arguments(parser):
    parser.add_argument('stage', choices=['prepare', 'reduce', 'spectra', 'fit', 'prompt', 'joint'])
    parser.add_argument('--root', type=Path, default=Path('results_ep241105a'))
    parser.add_argument('--cache', type=Path, help='Directory containing <obsid>.tar.gz; fetch missing files')
    parser.add_argument('--review', type=Path, help='Reviewed screening JSON required for spectra')
    parser.add_argument('--grades-checked', action='store_true', help='Confirm grade/PSF review before fitting')
    parser.add_argument('--nh-gal', type=float, help='Fixed Galactic NH in 1e22 cm^-2 (required for fit)')
    parser.add_argument('--gbm-dir', type=Path, help='Parent directory of bn241105671 for prompt')
    parser.add_argument('--afterglow-samples', type=Path, help='Optional paired Ekin_iso_erg,theta_deg draws (CSV)')


def cli_main_from_args(args):
    from . import events, spectra, prompt
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    dest = root / args.stage
    if dest.exists():
        raise FileExistsError(f'{dest} exists; use a new root to avoid mixing results')
    if args.stage == 'prompt':  # 3ML stores absolute paths in its result CSV.
        prompt.run(dest, args.gbm_dir)
    else:
        with TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / args.stage
            out.mkdir()
            if args.stage == 'prepare':
                events.prepare(out, args.cache or root / 'cache')
            elif args.stage == 'reduce':
                spectra.reduce(root / 'prepare', out)
            elif args.stage == 'spectra':
                spectra.extract(root / 'prepare', root / 'reduce', out, args.review)
            elif args.stage == 'fit':
                if not args.grades_checked:
                    raise ValueError('Review six grade diagnostics and PSFs first; pass --grades-checked only if acceptable')
                from .xfit import fit
                fit(root / 'spectra', out, args.nh_gal)
            else:
                prompt.joint(root, out, args.afterglow_samples)
            out.rename(dest)
    print(dest)
    return 0
