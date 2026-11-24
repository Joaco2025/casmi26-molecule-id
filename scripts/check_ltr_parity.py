"""Parity of the inference path with the LTR dataset path for one final LTRModel (in-sample).

Dataset side: the model's booster scores rows_<variant>.parquet of --data exactly as train_ltr.py does (first K rows
of each molecule, harness exclude_ident applied, add_relative over the window) and train_ltr.oof_rr gives rr@25.
Inference side: the per-molecule rr of run_validation.py --ltr (its _rr.json, the same model on the same holdouts,
going through rank_molecule -> candidate_frame -> ltr_order). Both must agree molecule by molecule.

Usage: check_ltr_parity.py --model DIR --data DIR --rr reports/validation_..._rr.json --holdouts H0 H1 ... --tag T
(--holdouts in the same order as given to run_validation.py). Writes reports/ltr_parity_<tag>.json and exits 1 when
any molecule differs.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.validation import CLASS_KEYS, seed_of  # noqa: E402

_SPEC = importlib.util.spec_from_file_location('casmi_train_ltr', Path(__file__).resolve().parent / 'train_ltr.py')


def _train_ltr():
    mod = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(mod)
    return mod


def validation_keys(vrr: dict, holdouts, variant: str) -> dict:
    """run_validation rr for ONE weights spec ({holdout index: {mid: rr}}) -> {'<variant>:<seed>:<mid>': rr}."""
    out = {}
    for h, d in vrr.items():
        seed = seed_of(holdouts[int(h)])
        for mid, v in d.items():
            out[f'{variant}:{seed}:{mid}'] = float(v)
    return out


def diff_report(dataset_rr: dict, valid_rr: dict, cls_of: dict, tol: float = 1e-9) -> dict:
    """Per-molecule comparison: key sets, number of differing molecules (overall and per class), mean rr per side
    and the first differing molecules."""
    only_d, only_v = sorted(set(dataset_rr) - set(valid_rr)), sorted(set(valid_rr) - set(dataset_rr))
    common = sorted(set(dataset_rr) & set(valid_rr))
    diff = [k for k in common if abs(dataset_rr[k] - valid_rr[k]) > tol]
    by_cls = {}
    for k in common:
        c = cls_of.get(k, '?')
        e = by_cls.setdefault(c, {'n': 0, 'n_diff': 0, 'mrr_dataset': 0.0, 'mrr_validation': 0.0})
        e['n'] += 1
        e['n_diff'] += k in set(diff)
        e['mrr_dataset'] += dataset_rr[k]
        e['mrr_validation'] += valid_rr[k]
    for e in by_cls.values():
        e['mrr_dataset'] /= max(e['n'], 1)
        e['mrr_validation'] /= max(e['n'], 1)
    return {'n_common': len(common), 'n_diff': len(diff), 'only_dataset': only_d[:20], 'n_only_dataset': len(only_d),
            'only_validation': only_v[:20], 'n_only_validation': len(only_v), 'by_class': by_cls,
            'examples': [{'key': k, 'cls': cls_of.get(k), 'dataset': dataset_rr[k], 'validation': valid_rr[k]}
                         for k in diff[:30]]}


def dataset_rr(model_dir, data, variant, seeds, holdouts_root, threads=8) -> tuple:
    """(rr dict, cls_of dict) of the model over the dataset rows, as train_ltr.py computes it."""
    from casmi.ltr import GROUP_COLS, LTRModel, add_relative, predict_scores
    tl = _train_ltr()
    model = LTRModel.load(model_dir)
    rows = pd.read_parquet(Path(data) / f'rows_{variant}.parquet')
    mols = pd.read_parquet(Path(data) / f'molecules_{variant}.parquet')
    rows, mols = rows[rows['seed'].isin(seeds)], mols[mols['seed'].isin(seeds)].reset_index(drop=True)
    rows = tl.restrict_k(rows, model.k)
    rows, mols = tl.apply_exclusions(rows, mols, tl.load_exclusions(holdouts_root, variant, seeds))
    rows = add_relative(rows, GROUP_COLS)
    tl.require_columns(rows, model.features)
    scores = predict_scores(model.booster, rows, model.features, num_threads=threads)
    rr = tl.oof_rr(rows, mols, scores, model.k)
    cls_of = {tl.mol_key(v, s, m): CLASS_KEYS[int(c)] for v, s, m, c in
              zip(mols['variant'], mols['seed'], mols['molecule_id'], mols['cls'])}
    return rr, cls_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--rr', required=True, help='run_validation.py _rr.json of the same model')
    ap.add_argument('--spec', default=None, help='weights key in --rr (default: the only one)')
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--variant', default='honest', choices=['std', 'honest'])
    ap.add_argument('--holdouts-root', default='data/artifacts')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()

    vall = json.loads(Path(args.rr).read_text())
    spec = args.spec or (list(vall)[0] if len(vall) == 1 else None)
    if spec is None:
        ap.error(f'--rr has several weights specs {list(vall)}: pass --spec')
    vrr = validation_keys(vall[spec], args.holdouts, args.variant)
    seeds = sorted({seed_of(h) for h in args.holdouts})
    drr, cls_of = dataset_rr(args.model, args.data, args.variant, seeds, args.holdouts_root, args.threads)
    rep = {'model': args.model, 'data': args.data, 'rr': args.rr, 'spec': spec, 'holdouts': args.holdouts,
           **diff_report(drr, vrr, cls_of)}
    out = Path('reports') / f'ltr_parity_{args.tag}.json'
    out.write_text(json.dumps(rep, indent=2))
    print(f'[{args.tag}] common={rep["n_common"]} differing={rep["n_diff"]} only_dataset={rep["n_only_dataset"]} '
          f'only_validation={rep["n_only_validation"]}', flush=True)
    for c, e in sorted(rep['by_class'].items()):
        print(f'  {c} n={e["n"]} differing={e["n_diff"]} mrr dataset={e["mrr_dataset"]:.4f} '
              f'validation={e["mrr_validation"]:.4f}', flush=True)
    for e in rep['examples'][:10]:
        print(f'  diff {e}', flush=True)
    print('wrote', out)
    sys.exit(1 if rep['n_diff'] or rep['n_only_dataset'] or rep['n_only_validation'] else 0)


if __name__ == '__main__':
    main()
