"""Cheap filters of the formula-conditioned encoder on harness v3.1, before any training.

  fenc_formulas.py --holdouts data/artifacts/holdout_v31_s{0,1,2} --enc-pred EP/s{0,1,2}.parquet --out runs/$ID/fenc_formulas

Per molecule: the mass-window frame (casmi.ranker.candidate_frame) and the rows the ranker sees
(casmi.select.select_rows, same arguments as the 0.320 base). Filter 1 (cost): distinct formulas in the window and in
the selection, (spectrum, formula) pairs and annotation seconds. Filter 2 (signal): fraction of the spectrum explained
by subformulas of each window formula (casmi.fencoder_data), truth formula vs the others, at the default tolerance
(15 ppm / 2 mDa) and a tight one (5 ppm / 1 mDa). Peaks within 0.5 Da of the precursor or above are left out of the
fractions (any window formula explains the precursor). The truth is used only to measure.

Writes OUT/formulas.parquet (seed, molecule_id, formula, n_window, n_sel, is_truth, expl_*), OUT/molecules.parquet and
OUT/summary.json; formulas.parquet is also the (molecule, formula) list scripts/predict_fenc.py runs on."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.fencoder_data import ADDUCT_ATOMS, Annotator, explained_fraction, formula_key, parse_formula  # noqa: E402
from casmi.spectra import clean_peaks  # noqa: E402

G = {}
TIGHT = dict(ppm=5.0, abs_tol=0.001)
STAT_COLS = ['expl_sqrt', 'expl_int', 'expl_peaks', 'expl_sqrt_t', 'expl_int_t', 'expl_peaks_t']


def spectra_of(group) -> list:
    """[(m/z float64, sqrt-normalised intensity, adduct)] of the molecule's usable spectra, encoder cleaning, without
    the precursor region; spectra with an adduct outside ADDUCT_ATOMS are skipped."""
    out = []
    for mz, it, prec, adduct in zip(group['ms2_mzs'], group['ms2_normalized_intensities'], group['precursor_mz'],
                                    group['adduct']):
        m, w = clean_peaks(mz, it, prec)
        keep = m < prec - 0.5
        if keep.any() and adduct in ADDUCT_ATOMS:
            out.append((m[keep].astype(np.float64), w[keep].astype(np.float64), adduct))
    return out


def formula_stats(spectra, counts, ann: Annotator, ann_tight: Annotator):
    """Mean over the spectra of the explained fractions under formula `counts` (STAT_COLS order); None when no
    spectrum can be annotated (the adduct needs atoms the formula lacks)."""
    rows = []
    for mz, w, adduct in spectra:
        a = ann(mz, counts, adduct)
        if a['pion'] is None:
            continue
        t = ann_tight(mz, counts, adduct)
        rows.append([explained_fraction(w, a['expl']), explained_fraction(w * w, a['expl']), float(a['expl'].mean()),
                     explained_fraction(w, t['expl']), explained_fraction(w * w, t['expl']), float(t['expl'].mean())])
    return np.mean(rows, axis=0) if rows else None


def window_keys(frame: pd.DataFrame) -> np.ndarray:
    """Canonical formula key of every frame row ('' when the formula cannot be represented); library-only rows carry
    no pool formula and get it from their SMILES."""
    cache, out = {}, []
    for f, smi in zip(frame['formula'], frame['smiles']):
        if not f:
            f = _smiles_formula(smi)
        if f not in cache:
            cache[f] = formula_key(parse_formula(f))
        out.append(cache[f])
    return np.array(out, dtype=object)


def _smiles_formula(smi):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return CalcMolFormula(mol) if mol is not None else ''


def process(task):
    from casmi.ranker import candidate_frame
    from casmi.select import select_rows
    from casmi.validation import CLASS_KEYS_V31
    seed, mid = task
    h, g = G['holdouts'][seed], G['groups'][(seed, mid)]
    t0 = time.perf_counter()
    first, frame = candidate_frame(g, G['lib'], G['idx'], G['tau'], h.exclude_rows.get(mid), h.exclude_ik14.get(mid),
                                   G['w'], G['analogs'], h.exclude_lib_ik.get(mid))
    t_frame = time.perf_counter() - t0
    truth_key = formula_key(parse_formula(_smiles_formula(g['truth_smiles'].iat[0])))
    spectra = spectra_of(g)
    mol = {'seed': seed, 'molecule_id': mid, 'cls': CLASS_KEYS_V31[int(g['cls'].iat[0])], 'n_frame': len(frame),
           'n_spectra': len(g), 'n_usable': len(spectra), 't_frame': t_frame, 'truth_formula': truth_key}
    if len(frame) == 0:
        return mol, []
    frame = frame.assign(_fkey=window_keys(frame))
    sel, k = select_rows(frame, G['enc'].get((seed, mid)), *G['select'])
    win = frame['_fkey'].value_counts()
    in_sel = sel['_fkey'].iloc[:k].value_counts()
    ann, tight = Annotator(), Annotator(**TIGHT)
    recs, t_ann = [], 0.0
    for key, n in win.items():
        rec = {'seed': seed, 'molecule_id': mid, 'formula': key, 'n_window': int(n), 'n_sel': int(in_sel.get(key, 0)),
               'is_truth': bool(key and key == truth_key)}
        if key:
            t1 = time.perf_counter()
            st = formula_stats(spectra, parse_formula(key), ann, tight)
            t_ann += time.perf_counter() - t1
            if st is not None:
                rec.update(zip(STAT_COLS, map(float, st)))
        recs.append(rec)
    top = win[win.index != ''].to_numpy()
    mol.update(n_sel=int(k), nf_window=int((win.index != '').sum()), nf_sel=int((in_sel.index != '').sum()),
               rows_no_formula=int(win.get('', 0)), truth_in_window=bool(truth_key in win.index),
               truth_in_sel=bool(truth_key in in_sel.index), t_ann=t_ann / 2,   # two tolerances were annotated
               **{f'cover_top{n}': float(top[:n].sum() / len(frame)) for n in (5, 10, 20, 50)})
    return mol, recs


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'seed': task[0], 'molecule_id': task[1], 'error': f'{exc!r}\n{traceback.format_exc()}'}, []


def signal_table(forms: pd.DataFrame, mols: pd.DataFrame, col: str) -> dict:
    """Per class, over the molecules whose truth formula is in the window and annotated: mean explained fraction of
    the truth formula and of the other formulas, P(truth > other) (ties count 0.5), share of molecules where no
    other formula explains more, and share of window rows whose formula explains at least as much as the truth's."""
    out = {}
    f = forms.dropna(subset=[col]).merge(mols[['seed', 'molecule_id', 'cls']], on=['seed', 'molecule_id'])
    for cls, d in f.groupby('cls'):
        rows = []
        for _, m in d.groupby(['seed', 'molecule_id'], sort=False):
            t = m.loc[m['is_truth'], col]
            o = m.loc[~m['is_truth']]
            if len(t) != 1 or len(o) == 0:
                continue
            t, ov, on = float(t.iat[0]), o[col].to_numpy(), o['n_window'].to_numpy()
            rows.append((t, ov.mean(), np.mean((t > ov) + 0.5 * (t == ov)), float((ov > t).sum() == 0),
                         float(on[ov >= t].sum() / max(on.sum(), 1)), len(ov)))
        if rows:
            r = np.array(rows)
            out[cls] = {'n': len(r), 'truth': float(r[:, 0].mean()), 'others': float(r[:, 1].mean()),
                        'p_truth_gt_other': float(r[:, 2].mean()), 'truth_is_max': float(r[:, 3].mean()),
                        'other_rows_ge_truth': float(r[:, 4].mean()), 'other_formulas_median': float(np.median(r[:, 5]))}
    return out


def cost_table(mols: pd.DataFrame) -> dict:
    out = {}
    for cls, d in list(mols.groupby('cls')) + [('all', mols)]:
        q = lambda c: [float(x) for x in d[c].quantile([0.5, 0.9, 0.99]).tolist()] + [float(d[c].max())]   # noqa: E731
        out[cls] = {'n': len(d), 'n_frame': q('n_frame'), 'nf_window': q('nf_window'), 'nf_sel': q('nf_sel'),
                    'pairs_window_mean': float((d['nf_window'] * d['n_usable']).mean()),
                    'pairs_sel_mean': float((d['nf_sel'] * d['n_usable']).mean()),
                    't_ann_mean': float(d['t_ann'].mean()), 'rows_no_formula_mean': float(d['rows_no_formula'].mean()),
                    'truth_in_window': float(d['truth_in_window'].mean()), 'truth_in_sel': float(d['truth_in_sel'].mean()),
                    **{c: float(d[c].mean()) for c in d.columns if c.startswith('cover_top')}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdouts', nargs='+', required=True)
    ap.add_argument('--enc-pred', nargs='+', required=True, help='encoder predictions that drive the selection')
    ap.add_argument('--select', default='500,800,1')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    ap.add_argument('--analogs', default='data/artifacts/analogs_val')
    ap.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    ap.add_argument('--tau', type=float, default=0.8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='first N molecules per holdout (smoke)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True)   # FileExistsError: never overwrite
    from casmi.analogs import AnalogIndex
    from casmi.candidates import CandidateIndex
    from casmi.library import SpectralLibrary
    from casmi.ranker import RankWeights
    from casmi.validation import Holdout, load_enc_pred, seed_of
    holdouts = {seed_of(p): Holdout.load(p) for p in args.holdouts}
    groups = {(s, m): g for s, h in holdouts.items() for m, g in h.queries.groupby('molecule_id', sort=False)}
    tasks = list(groups)
    if args.limit:
        tasks = [t for s in holdouts for t in [t for t in tasks if t[0] == s][:args.limit]]
    a, b, c = args.select.split(',')
    G.update(holdouts=holdouts, groups=groups, enc=load_enc_pred(args.enc_pred), select=(int(a), int(b), bool(int(c))),
             lib=SpectralLibrary.load(args.library, mmap=True), idx=CandidateIndex(args.candidates),
             analogs=AnalogIndex.load(args.analogs, mmap=True), w=RankWeights.parse(args.weights), tau=args.tau)
    # compile the numba kernel once in the parent, before the fork (never `process`: it imports lightgbm, and a
    # parent that loaded libgomp deadlocks its forked workers)
    Annotator()(np.array([56.0495]), 'C8H10N4O2', '[M+H]+')
    t0 = time.time()
    mols, forms = [], []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, (m, f) in enumerate(pool.imap_unordered(_safe, tasks, chunksize=2), 1):
            mols.append(m)
            forms += f
            if i % 300 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    mols = pd.DataFrame(mols)
    if 'error' in mols and mols['error'].notna().any():
        print(f'ERRORS {int(mols["error"].notna().sum())}:', mols.loc[mols['error'].notna(), 'error'].head(2).tolist())
        mols = mols[mols['error'].isna()].drop(columns=['error'])
    mols = mols[mols['n_frame'] > 0].reset_index(drop=True)
    forms = pd.DataFrame(forms)
    mols.to_parquet(out / 'molecules.parquet', index=False)
    forms.to_parquet(out / 'formulas.parquet', index=False)
    summary = {'cost': cost_table(mols), 'signal': {c: signal_table(forms, mols, c) for c in STAT_COLS},
               'seconds': time.time() - t0, 'molecules': len(mols)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(f'{len(mols)} molecules, {len(forms)} (molecule, formula) rows in {time.time() - t0:.0f}s\n')
    print('| class | n | frame rows p50/p90/p99/max | formulas in window | formulas in selection | pairs/molecule window | '
          'pairs/molecule selection | annotation s/molecule | rows covered by top 10 / 20 / 50 formulas | truth formula in selection |')
    print('|---' * 10 + '|')
    fmt = lambda v: ' / '.join(f'{x:.0f}' for x in v)   # noqa: E731
    for cls, r in summary['cost'].items():
        print(f'| {cls} | {r["n"]} | {fmt(r["n_frame"])} | {fmt(r["nf_window"])} | {fmt(r["nf_sel"])} | '
              f'{r["pairs_window_mean"]:.0f} | {r["pairs_sel_mean"]:.0f} | {r["t_ann_mean"]:.2f} | '
              f'{r["cover_top10"]:.3f} / {r["cover_top20"]:.3f} / {r["cover_top50"]:.3f} | {r["truth_in_sel"]:.3f} |')
    for col in STAT_COLS:
        print(f'\n{col}\n| class | n | truth formula | other formulas | P(truth > other) | no other formula above truth | '
              'window rows (other formulas) >= truth | other formulas (median) |\n' + '|---' * 8 + '|')
        for cls, r in summary['signal'][col].items():
            print(f'| {cls} | {r["n"]} | {r["truth"]:.3f} | {r["others"]:.3f} | {r["p_truth_gt_other"]:.3f} | '
                  f'{r["truth_is_max"]:.3f} | {r["other_rows_ge_truth"]:.3f} | {r["other_formulas_median"]:.0f} |')


if __name__ == '__main__':
    main()
