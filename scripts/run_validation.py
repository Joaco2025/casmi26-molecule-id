"""Score the ranker on one or more local holdouts; writes reports/validation_<date>_<tag>.json.

Per weights config: metrics per holdout, mean +- sd across holdouts, and a paired bootstrap against the first
config (per-molecule reciprocal ranks of all holdouts concatenated; also saved to reports/validation_<date>_<tag>_rr.json).
"""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.analogs import AnalogIndex  # noqa: E402
from casmi.candidates import CandidateIndex  # noqa: E402
from casmi.library import SpectralLibrary  # noqa: E402
from casmi.metric import identity  # noqa: E402
from casmi.ranker import RankWeights, rank_molecule  # noqa: E402
from casmi.submit import make_submission  # noqa: E402
from casmi.validation import (CLASS_KEYS_V31, Holdout, evaluate, load_enc_pred, paired_bootstrap,  # noqa: E402
                             paired_bootstrap_by_class, reduced_pool_variant, seed_of)


def aggregate(per_holdout: list) -> dict:
    """mean and sd (ddof=1, 0 for a single holdout) of every numeric metric across holdouts."""
    out = {}
    for key in per_holdout[0]:
        vals = np.array([r[key] for r in per_holdout], float)
        out[key] = {'mean': float(vals.mean()), 'sd': float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return out


def cluster_of(holdouts: list) -> dict:
    """"<holdout i>:<molecule_id>" -> identity of the truth structure; the same molecule drawn in several holdouts
    (or as several spectra) is one cluster for the bootstrap."""
    out = {}
    for i, h in enumerate(holdouts):
        for m, smi in h.queries.groupby('molecule_id')['truth_smiles'].first().items():
            out[f'{i}:{m}'] = identity(smi) or f'{i}:{m}'
    return out


def write_rr(rr_all: dict, path) -> None:
    """Persist per-molecule reciprocal ranks as {weights spec: {holdout index: {molecule_id: rr}}} (JSON)."""
    out = {}
    for spec, d in rr_all.items():
        for key, v in d.items():
            h, _, m = key.partition(':')
            out.setdefault(spec, {}).setdefault(h, {})[m] = v
    Path(path).write_text(json.dumps(out))


ENC_FEATURE_NAMES = ('enc_cos', 'enc_tani', 'enc_cos_rel', 'enc_tani_rel')   # = casmi.ltr.ENC_FEATURES (no lightgbm here)


def enc_args_error(features, enc_pred):
    """Error text when --enc-pred does not fit the --ltr model, else None: a model with encoder features needs the
    predictions (without them every enc_* would silently be 0), and predictions for a model without them are a
    mistaken invocation."""
    wants = any(f in ENC_FEATURE_NAMES for f in features)
    if wants and not enc_pred:
        return 'the --ltr model uses encoder features: pass --enc-pred (predict_encoder.py parquets of these holdouts)'
    if enc_pred and not wants:
        return '--enc-pred given but the --ltr model has no encoder features'
    return None


def enc_probs_for(enc, holdout_path, molecule_id):
    """Encoder probabilities of `molecule_id` in the holdout at `holdout_path` (seed from its _s<seed> suffix)."""
    if enc is None:
        return None
    return enc.get((seed_of(holdout_path), molecule_id))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--holdouts', nargs='+', default=['data/artifacts/holdout'])
    ap.add_argument('--weights', nargs='+', default=['pop=1,coconut=1,lib=2,analog=0'],
                    help='RankWeights.parse strings; the first is the bootstrap baseline')
    ap.add_argument('--analogs', default=None, help='AnalogIndex dir (required when any analog weight is nonzero)')
    ap.add_argument('--ltr', default=None, help='LTRModel dir: sanity check + timing of the learned reranker; the '
                    'model is trained on these molecules so the numbers are in-sample and NOT for decisions')
    ap.add_argument('--enc-pred', nargs='+', default=None, help='predict_encoder.py parquets (source = '
                    '.../holdout_*_s<seed>/queries.parquet): encoder probabilities passed to an --ltr model with enc_*')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--tag', default='full', help='label for the pool used, e.g. full or no-pubchem')
    ap.add_argument('--reduced-pool', action='store_true', help='the pool has no PubChem: hide class-6 truths from it')
    args = ap.parse_args()

    configs = [(s, RankWeights.parse(s)) for s in args.weights]
    if args.analogs is None and any(w.analog != 0 for _, w in configs):
        ap.error('a nonzero analog weight requires --analogs')
    lib = SpectralLibrary.load(args.library, mmap=True)
    idx = CandidateIndex(args.candidates)
    analogs = AnalogIndex.load(args.analogs, mmap=True) if args.analogs else None
    ltr = None
    if args.ltr:
        from casmi.ltr import LTRModel   # lazy: lightgbm only when asked; booster loads per worker process
        ltr = LTRModel.load(args.ltr)
        print('WARNING --ltr: in-sample sanity check, do not use these numbers to choose a ranker', flush=True)
    err = enc_args_error(ltr.features if ltr is not None else [], args.enc_pred)
    if err:
        ap.error(err)
    enc = load_enc_pred(args.enc_pred) if args.enc_pred else None
    if enc is not None:
        print(f'enc-pred: {len(enc)} (seed, molecule) predictions', flush=True)
    holdouts = [(p, Holdout.load(p)) for p in args.holdouts]
    if args.reduced_pool:   # v3.1: class-6 truths (PubChem-only) are unreachable on a pool without PubChem
        holdouts = [(p, reduced_pool_variant(h)) for p, h in holdouts]

    report = {'tag': args.tag, 'tau': args.tau, 'holdouts': args.holdouts, 'results': {}}
    rr_all = {}   # weights spec -> {"<holdout i>:<molecule_id>": rr}; saved by write_rr
    cls_of = {f"{i}:{m}": CLASS_KEYS_V31[int(c)] for i, (_, h) in enumerate(holdouts)
              for m, c in h.queries.groupby('molecule_id')['cls'].first().items()}
    clusters = cluster_of([h for _, h in holdouts])
    for spec, w in configs:
        per_holdout, rr_all[spec] = {}, {}
        for i, (path, h) in enumerate(holdouts):
            def rank(g, h=h, w=w, path=path):
                m = g['molecule_id'].iat[0]
                return rank_molecule(g, lib, idx, tau=args.tau, exclude_rows=h.exclude_rows.get(m),
                                     exclude_ik14=h.exclude_ik14.get(m), exclude_ident=h.exclude_ident.get(m),
                                     weights=w, analogs=analogs, exclude_lib_ik=h.exclude_lib_ik.get(m), ltr=ltr,
                                     enc_probs=enc_probs_for(enc, path, m))
            ids = pd.DataFrame({'molecule_id': h.queries['molecule_id'].unique()})
            t0 = time.time()
            sub = make_submission(h.queries, ids, rank, workers=args.workers)
            res = evaluate({m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles)}, h)
            rr_all[spec].update({f'{i}:{m}': v for m, v in res.pop('rr').items()})
            res['sec_per_molecule'] = (time.time() - t0) / len(ids)
            per_holdout[path] = res
            print(f'[{spec}] {path} ' + ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                                                 for k, v in res.items()), flush=True)
        entry = {'weights': spec, 'per_holdout': per_holdout, 'aggregate': aggregate(list(per_holdout.values()))}
        report['results'][spec] = entry
        a = entry['aggregate']
        print(f'[{spec}] mean+-sd over {len(holdouts)} holdouts: ' + ' '.join(
            f'{k}={v["mean"]:.4f}+-{v["sd"]:.4f}' for k, v in a.items() if k.startswith('mrr')), flush=True)

    base = configs[0][0]
    for spec, _ in configs[1:]:
        boot = paired_bootstrap(rr_all[base], rr_all[spec])
        report['results'][spec]['bootstrap_vs_first'] = boot
        by_cls = paired_bootstrap_by_class(rr_all[base], rr_all[spec], cls_of, clusters=clusters)
        report['results'][spec]['bootstrap_vs_first_by_class'] = by_cls
        report['results'][spec]['bootstrap_vs_first_by_class_iid'] = paired_bootstrap_by_class(
            rr_all[base], rr_all[spec], cls_of)
        for key, b in by_cls.items():
            print(f'[{spec}] vs [{base}] class {key} (cluster) n={b["n"]} diff={b["diff"]:+.4f} CI95=({b["lo"]:+.4f}, {b["hi"]:+.4f})', flush=True)
        print(f'[{spec}] vs [{base}] diff={boot["diff"]:+.4f} CI95=({boot["lo"]:+.4f}, {boot["hi"]:+.4f})', flush=True)

    out = Path('reports') / f'validation_{dt.date.today().isoformat()}_{args.tag}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print('wrote', out)
    rr_out = out.with_name(out.stem + '_rr.json')
    write_rr(rr_all, rr_out)
    print('wrote', rr_out)


if __name__ == '__main__':
    main()
