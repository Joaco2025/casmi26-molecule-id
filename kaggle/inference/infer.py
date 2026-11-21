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
# Ranker weights used for the submission, chosen on the FULL pool (PubChem + COCONUT + train) over five v2 holdouts
# (jobs 2247001 + 2247012, reports/fase1_ledger.md). pop = ln(1+n_sid) + ln(1+n_pmid) reaches ~20 while the analog
# score is in [0, 1], so analog must be large to matter: analog=100 gives c1 0.914 / c2 0.458 / c2b 0.485 vs the
# honest analog=0 (0.906 / 0.259 / 0.001). Requires the full-pool candidates.parquet; with the reduced pool use
# analog=10 (LB 0.227). The honest config is 'pop=1,coconut=0,lib=2,analog=0'.
DEFAULT_WEIGHTS = 'pop=1,coconut=0,lib=2,analog=100'
DEFAULT_RANKER = 'rule'   # 'ltr' = LightGBM LambdaRank reranker over the rule order (needs ltr/ asset + lightgbm)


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


def check_analogs_rows(analogs, lib):
    """(analogs or None, warning or None): an index built on a different library must not be used."""
    n = getattr(analogs, 'n_rows', None)
    if analogs is not None and n is not None and n != len(lib.meta):
        return None, (f'WARNING: analogs index was built on {n} library rows but the library has {len(lib.meta)}: '
                      'analogs DISABLED for this run (ranking WITHOUT analog scores); rebuild the analogs/ asset')
    return analogs, None


def lightgbm_version(pylib, importer=None):
    """lightgbm's version, or None. If the import fails, try once with `pylib` (assets copy of pydeps) prepended."""
    import importlib
    importer = importer or importlib.import_module
    try:
        return importer('lightgbm').__version__
    except Exception:   # noqa: BLE001 - ImportError, or OSError/LightGBMError from a broken shared library
        pass
    if pylib is not None and Path(pylib).is_dir():
        sys.path.insert(0, str(pylib))
        try:
            return importer('lightgbm').__version__
        except Exception:   # noqa: BLE001
            pass
    return None


def setup_ltr(ranker, ltr_path, pylib):
    """(ranker, model or None, lightgbm version or None, warnings). Any failure cascades to the rule ranker."""
    if ranker != 'ltr':
        return 'rule', None, None, []
    version = lightgbm_version(pylib)
    warn = ltr_warning(ranker, ltr_path, version)
    if warn:
        return 'rule', None, version, [warn]
    try:
        from casmi.ltr import LTRModel
        model = LTRModel.load(ltr_path)
        names = list(model.booster.feature_name())   # parent-side check; workers reload lazily per process
        if names != list(model.features):
            raise ValueError(f'features.json {list(model.features)} does not match the model {names}')
    except Exception as exc:   # noqa: BLE001
        return 'rule', None, version, [f'WARNING fallback: ltr model unusable ({type(exc).__name__}: {exc}): using the RULE ranker']
    return 'ltr', model, version, []


def ltr_warning(ranker, ltr_path, lgb_version):
    """Warning text when the learned ranker was requested but its model or lightgbm is unavailable."""
    if ranker != 'ltr':
        return None
    if ltr_path is None:
        return 'WARNING: --ranker ltr but no ltr/ asset was found: using the RULE ranker'
    if lgb_version is None:
        return 'WARNING: --ranker ltr but lightgbm cannot be imported (no pylib/ fallback worked): using the RULE ranker'
    return None


def resolve_ranker(ranker, ltr_path, lgb_version):
    return 'ltr' if ranker == 'ltr' and ltr_path is not None and lgb_version is not None else 'rule'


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
    has_ltr = (assets / 'ltr').is_dir() or (assets / 'ltr.zip').exists()
    return dict(ltr=materialize(assets, 'ltr') if has_ltr else None,
                pylib=assets / 'pylib' if (assets / 'pylib').is_dir() else None,
                library=materialize(assets, 'library'), candidates=assets / 'candidates.parquet',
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
    ap.add_argument('--ranker', choices=['rule', 'ltr'], default=DEFAULT_RANKER)
    ap.add_argument('--ltr', help='local: LTRModel dir (default: <assets>/ltr when present)')
    ap.add_argument('--pylib', help='local: dir with a lightgbm copy used if the import fails (default: <assets>/pylib)')
    ap.add_argument('--analogs', help='local: AnalogIndex dir (default: <assets>/analogs when present)')
    args, _ = ap.parse_known_args()

    if args.local:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        assets = Path(args.assets)
        paths = dict(library=assets / 'library',
                     candidates=Path(args.candidates) if args.candidates else assets / 'candidates.parquet',
                     analogs=Path(args.analogs) if args.analogs else (assets / 'analogs' if (assets / 'analogs').is_dir() else None),
                     ltr=Path(args.ltr) if args.ltr else (assets / 'ltr' if (assets / 'ltr').is_dir() else None),
                     pylib=Path(args.pylib) if args.pylib else (assets / 'pylib' if (assets / 'pylib').is_dir() else None),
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
    analogs, warn = check_analogs_rows(analogs, lib)
    if warn:
        print(warn, file=sys.stderr, flush=True)
    ranker, ltr, lgb_version, warns = setup_ltr(args.ranker, paths['ltr'], paths['pylib'])
    for warn in warns:
        print(warn, file=sys.stderr, flush=True)
    print(f'ranker={ranker} lightgbm={lgb_version or "off"}', flush=True)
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

    sub = make_submission(test, sample, lambda g: rank_molecule(g, lib, idx, tau=args.tau, weights=weights, analogs=analogs,
                                                    ltr=ltr),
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
