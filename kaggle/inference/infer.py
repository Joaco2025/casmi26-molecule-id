"""CASMI26 ruta-3 inference: library search + PubChem/COCONUT pool with popularity prior.

On Kaggle (internet off) it installs RDKit from the official metric wheel, finds the assets dataset by marker
file and writes /kaggle/working/submission.csv. With --local it runs on local paths for timing checks.
"""
import argparse
import glob
import resource
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()

# Ranker weights used for the submission (phase 1.5, job 2246790, 5 holdouts, reduced pool). analog=10 meets the exit
# criterion: c2b +0.4477 [+0.4259, +0.4703] vs honest (>= +0.08, lo > 0) and c1 +0.0025 (drop <= 0.005);
# analog=30 is excluded (c1 -0.0058). PROVISIONAL until measured on the full PubChem pool (reports/fase1_ledger.md).
DEFAULT_WEIGHTS = 'pop=1,coconut=0,lib=2,analog=10'


def find(pattern: str) -> Path:
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[0])


def materialize(assets: Path, name: str) -> Path:
    """Dataset folders may arrive as folders or as <name>.zip; return a usable folder."""
    if (assets / name).is_dir():
        return assets / name
    import zipfile
    dest = Path('/kaggle/working') / name
    with zipfile.ZipFile(assets / f'{name}.zip') as z:
        z.extractall(dest)
    inner = dest / name
    return inner if inner.is_dir() else dest


def analog_warning(weights, analogs_path):
    """Warning text when analog weight is nonzero but the analogs/ asset is missing (None otherwise)."""
    if weights.analog != 0 and analogs_path is None:
        return (f'WARNING: weights have analog={weights.analog:g} but no analogs/ asset was found '
                '(Kaggle dataset lacks analogs/ or --analogs not given): ranking WITHOUT analog scores')
    return None


def kaggle_setup():
    try:
        import rdkit  # noqa: F401
    except ImportError:
        wheel_dir = find('rdkit-2026.3.3-*.whl').parent
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                        f'--find-links={wheel_dir}', 'rdkit==2026.3.3'], check=True)
    assets = find('candidates.parquet').parent
    sys.path.insert(0, str(materialize(assets, 'code')))
    comp = find('sample_submission.csv').parent
    has_analogs = (assets / 'analogs').is_dir() or (assets / 'analogs.zip').exists()
    return dict(library=materialize(assets, 'library'), candidates=assets / 'candidates.parquet',
                analogs=materialize(assets, 'analogs') if has_analogs else None,
                test=comp / 'test.parquet', sample=comp / 'sample_submission.csv',
                out=Path('/kaggle/working/submission.csv'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local', action='store_true')
    ap.add_argument('--queries', help='local: test-schema parquet (e.g. holdout queries)')
    ap.add_argument('--sample', help='local: sample_submission.csv fixing row order (default: queries order)')
    ap.add_argument('--assets', default='data/artifacts')
    ap.add_argument('--candidates', help='local: candidate pool parquet (default: <assets>/candidates.parquet)')
    ap.add_argument('--out', default='data/local_submission.csv')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tau', type=float, default=0.80)
    ap.add_argument('--weights', default=DEFAULT_WEIGHTS, help='RankWeights spec, e.g. pop=1,coconut=0,lib=2,analog=3')
    ap.add_argument('--analogs', help='local: AnalogIndex dir (default: <assets>/analogs when present)')
    args, _ = ap.parse_known_args()

    if args.local:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        assets = Path(args.assets)
        paths = dict(library=assets / 'library',
                     candidates=Path(args.candidates) if args.candidates else assets / 'candidates.parquet',
                     analogs=Path(args.analogs) if args.analogs else (assets / 'analogs' if (assets / 'analogs').is_dir() else None),
                     test=Path(args.queries), sample=Path(args.sample) if args.sample else None,
                     out=Path(args.out))
    else:
        paths = kaggle_setup()

    import pandas as pd
    from casmi.candidates import CandidateIndex
    from casmi.library import SpectralLibrary
    from casmi.analogs import AnalogIndex
    from casmi.ranker import RankWeights, molecule_mass, rank_molecule
    from casmi.submit import make_submission, validate_submission

    lib = SpectralLibrary.load(paths['library'], mmap=True)
    idx = CandidateIndex(paths['candidates'])
    weights = RankWeights.parse(args.weights)
    warn = analog_warning(weights, paths['analogs'])
    if warn:
        print(warn, file=sys.stderr, flush=True)
    analogs = AnalogIndex.load(paths['analogs'], mmap=True) if paths['analogs'] and weights.analog != 0 else None
    print(f'weights={weights} analogs={"on" if analogs is not None else "off"}', flush=True)
    test = pd.read_parquet(paths['test'])
    sample = (pd.read_csv(paths['sample']) if paths['sample'] else
              pd.DataFrame({'molecule_id': test['molecule_id'].unique()}))
    print(f'loaded in {time.time() - T0:.0f}s: library={len(lib.meta):,} pool={len(idx.mass):,} '
          f'test_spectra={len(test)} molecules={len(sample)}', flush=True)

    def fallback(g):
        if not len(g):
            return ['C']
        return idx.nearest(molecule_mass(g), 25)['smiles'].tolist()[:25] or ['C']

    sub = make_submission(test, sample, lambda g: rank_molecule(g, lib, idx, tau=args.tau, weights=weights, analogs=analogs),
                          workers=args.workers, fallback=fallback)
    paths['out'].parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(paths['out'], index=False)
    try:  # the file is already written: a stricter-than-official check must never cost the submission
        validate_submission(sub, sample)
        print('submission valid', flush=True)
    except ValueError as exc:
        print(f'WARNING submission check: {exc}', flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    rss_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    print(f'wrote {paths["out"]} rows={len(sub)} seconds={time.time() - T0:.0f} '
          f'max_rss_gb={rss:.2f} max_child_rss_gb={rss_children:.2f}', flush=True)


if __name__ == '__main__':
    main()
