"""Why is the truth missing from the rows the ranker scores? Stage-by-stage diagnosis on the real retrieval path.

For every molecule of the chosen classes whose truth is ABSENT from the scored rows of the production exports (the
per-question records of scripts/weak_group_anatomy.py --rec-out, bucket == 'absent'), re-run the retrieval of
scripts/export_topn_v31.py (casmi.ranker.candidate_frame -> casmi.select.select_rows -> the k-row head of
casmi.gen_rank.pool_gen_frame and its exclude_ident filter) and name the stage that lost the truth:

  a_outside_window     the truth is not in the mass-window frame and its monoisotopic mass is farther than the
                       window tolerance from the inferred neutral mass (casmi.ranker.molecule_mass)
  a_hidden             not in the frame because the holdout hides its ik14 from the pool (exclude_ik14)
  b_selection_cut      in the frame, but not among the k rows casmi.select.select_rows keeps (rule / COCONUT / encoder)
  c_excluded_ident     among the selected rows but dropped by exclude_ident (harness filter)
  d_not_in_pool        inside the window but the pool has no row of that identity at the truth's own mass
  d_window_unmatched   the pool holds it at its own mass and the mass is inside the window, yet the frame misses it
  d_scored_elsewhere   selected and not excluded (should be scored: export cap / failure)
  d_truth_unparsable   truth without an identity / formula mass

For a_outside_window: the ppm error of the molecule mass and of every spectrum, and the adduct hypotheses (same
polarity, ADDUCT_DELTA + a few extras) under which some spectrum's precursor would put the truth inside the window.
For b_selection_cut: frame size, the truth's rule rank, encoder-cosine rank over the whole frame, COCONUT membership.

  single_mode_recall.py diagnose --rec runs/weak_group_anatomy_rec_2026-11-30.parquet \
      --spec v2h=data/artifacts/holdout_v2h_s:data/artifacts/enc_pred_2247113 \
             v31=data/artifacts/holdout_v31_s:$ROOT/runs/2247525/enc_pred \
      --classes v2h:c2,v31:c2p,v31:c2q --out reports/lessons/single_mode_recall_diag_<job>.json --rows-out <parquet>

Uses the truth only to measure; nothing here is a feature. Refuses to overwrite its outputs."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.chem import ADDUCT_DELTA  # noqa: E402

PROTON = ADDUCT_DELTA['[M+H]+']
# Extra hypotheses beyond ADDUCT_DELTA: (name, mode, multiplier of M, delta) with m/z = mult * M + delta.
EXTRA = [('[M+H-NH3]+', 'positive', 1, PROTON - 17.026549), ('[M+ACN+H]+', 'positive', 1, 42.033823),
         ('[M+H-CO2]+', 'positive', 1, PROTON - 43.989829), ('[2M+H]+', 'positive', 2, PROTON),
         ('[2M+Na]+', 'positive', 2, ADDUCT_DELTA['[M+Na]+']), ('[M+2H]2+', 'positive', 0.5, PROTON),
         ('[M+H]+ 13C', 'positive', 1, PROTON + 1.003355), ('[2M-H]-', 'negative', 2, -PROTON),
         ('[M-H]- 13C', 'negative', 1, -PROTON + 1.003355)]
STAGES = ['a_outside_window', 'a_hidden', 'b_selection_cut', 'c_excluded_ident', 'd_not_in_pool',
          'd_window_unmatched', 'd_scored_elsewhere', 'd_truth_unparsable']


# ---------------------------------------------------------------- pure functions (tests/test_single_mode_recall.py)

def hypotheses(mode: str):
    """[(name, multiplier, delta)] of one polarity: ADDUCT_DELTA entries (sign of the name) + EXTRA."""
    pos = str(mode).lower() == 'positive'
    out = [(a, 1, d) for a, d in ADDUCT_DELTA.items() if a.endswith('+') == pos]
    out += [(n, m, d) for n, md, m, d in EXTRA if (md == 'positive') == pos]
    return out


def mz_of(mass: float, mult: float, delta: float, name: str = '') -> float:
    """m/z of a neutral mass under one hypothesis ([M+2H]2+ is (M + 2H) / 2)."""
    if name == '[M+2H]2+':
        return (mass + 2 * PROTON) / 2
    return mult * mass + delta


def recovering_adducts(precursors, modes, tmass: float, tol_ppm: float) -> list:
    """Sorted hypotheses under which at least one spectrum's precursor lies within tol_ppm of the m/z the truth's
    monoisotopic mass would give."""
    out = set()
    for p, m in zip(precursors, modes):
        if p is None or not np.isfinite(p):
            continue
        for name, mult, delta in hypotheses(m):
            mz = mz_of(tmass, mult, delta, name)
            if abs(p - mz) / mz * 1e6 <= tol_ppm:
                out.add(name)
    return sorted(out)


def spectrum_ppm(precursors, adducts, tmass: float) -> list:
    """Per spectrum: ppm error of its neutral mass (labelled adduct) against tmass; None when the adduct is unknown."""
    out = []
    for p, a in zip(precursors, adducts):
        d = ADDUCT_DELTA.get(a)
        out.append(None if d is None or tmass is None else float((p - d - tmass) / tmass * 1e6))
    return out


def classify(truth_ok: bool, in_frame: bool, hidden: bool, mol_ppm, tol: float, in_pool_own: bool,
             selected: bool, excluded: bool) -> str:
    """Stage that lost the truth (see the module docstring), checked in pipeline order."""
    if not truth_ok:
        return 'd_truth_unparsable'
    if not in_frame:
        if hidden:
            return 'a_hidden'
        if mol_ppm is None or not np.isfinite(mol_ppm) or abs(mol_ppm) > tol:
            return 'a_outside_window'
        return 'd_window_unmatched' if in_pool_own else 'd_not_in_pool'
    if not selected:
        return 'b_selection_cut'
    if excluded:
        return 'c_excluded_ident'
    return 'd_scored_elsewhere'


def window_tol(n_by_tol: dict) -> float:
    """Tolerance casmi.ranker._pool used: the first of the ladder with rows; inf when it fell back to nearest."""
    for tol in sorted(n_by_tol):
        if n_by_tol[tol] > 0:
            return float(tol)
    return float('inf')


def ce_bucket(has_mh_ce, n_ce, n: int) -> np.ndarray:
    """'MH_with_CE' ([M+H]+ spectrum with a collision energy), 'CE_other' (some energy, not on [M+H]+), 'no_CE'."""
    mh = np.zeros(n, bool) if has_mh_ce is None else pd.Series(has_mh_ce).fillna(False).astype(bool).to_numpy()
    nce = np.zeros(n) if n_ce is None else pd.Series(n_ce).fillna(0).to_numpy(float)
    return np.where(mh, 'MH_with_CE', np.where(nce > 0, 'CE_other', 'no_CE'))


def spread_ppm(masses) -> float:
    """(max - min) / median of a molecule's per-spectrum neutral masses, in ppm (0 for fewer than two; NaN if none)."""
    m = np.asarray([x for x in masses if x is not None and np.isfinite(x)], float)
    if len(m) == 0:
        return float('nan')
    return float((m.max() - m.min()) / np.median(m) * 1e6)


def rescue_flags(mol_ppm, n_spec_in_tol, tol: float = 10.0, wide: float = 20.0) -> dict:
    """Which mass-window repair would have put an outside-window truth back in the window: 'union' (some spectrum's
    own neutral mass is within tol: query every spectrum's window), 'wide' (the median mass is within `wide`)."""
    union = bool(n_spec_in_tol and n_spec_in_tol > 0)
    wide_ok = mol_ppm is not None and np.isfinite(mol_ppm) and abs(mol_ppm) <= wide
    return {'union': union, 'wide': bool(wide_ok), 'either': bool(union or wide_ok)}


def leader_changes(rr_a: dict, rr_b: dict) -> dict:
    """Over the common keys: correct leaders lost (rr 1 in a, below 1 in b) and gained (the reverse)."""
    common = set(rr_a) & set(rr_b)
    return {'lost': int(sum(1 for k in common if rr_a[k] >= 1.0 > rr_b[k])),
            'gained': int(sum(1 for k in common if rr_b[k] >= 1.0 > rr_a[k])), 'n': len(common)}


def stage_table(rows: pd.DataFrame, by: list) -> dict:
    """{group: {n, stage: share}} of the diagnosed rows."""
    out = {}
    for key, g in rows.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        vc = g['stage'].value_counts()
        out[' / '.join(map(str, key))] = {'n': int(len(g)), **{s: float(vc.get(s, 0)) / len(g) for s in STAGES
                                                                if vc.get(s, 0)}}
    return out


# ---------------------------------------------------------------- worker

G = {}


def process(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.chem import formula_mass
    from casmi.metric import identity, std_ik14
    from casmi.ranker import PPM_LADDER, candidate_frame, molecule_mass
    from casmi.select import select_rows
    variant, seed, mid = task
    h = G['holdouts'][(variant, seed)]
    g = G['groups'][(variant, seed, mid)]
    tsmi = g['truth_smiles'].iat[0]
    truth = identity(tsmi)
    mol = Chem.MolFromSmiles(tsmi) if isinstance(tsmi, str) else None
    tmass = formula_mass(CalcMolFormula(mol)) if mol is not None else None
    mass = molecule_mass(g)
    ex14 = h.exclude_ik14.get(mid)
    n_by_tol = {}
    for tol in PPM_LADDER:
        n_by_tol[tol] = len(G['idx'].query(mass, tol, exclude_ik14=ex14))
        if n_by_tol[tol]:
            break
    tol = window_tol(n_by_tol)
    rec = {'key': f'{variant}:{seed}:{mid}', 'variant': variant, 'seed': seed, 'molecule_id': mid,
           'mass': mass, 'tmass': tmass, 'tol': tol,
           'mol_ppm': float((mass - tmass) / tmass * 1e6) if tmass else np.nan,
           'n_spec': len(g), 'adducts': '|'.join(sorted(set(map(str, g['adduct'])))),
           'modes': '|'.join(sorted(set(map(str, g['ionization_mode']))))}
    for c in ('instrument_type', 'ingest_lib', 'source', 'library'):
        if c in g.columns:
            rec[c] = '|'.join(sorted(set(map(str, g[c]))))
    sp = spectrum_ppm(g['precursor_mz'].to_numpy(float), g['adduct'].tolist(), tmass)
    rec['spec_ppm'] = json.dumps([None if x is None else round(x, 1) for x in sp])
    rec['n_spec_in_tol'] = int(sum(1 for x in sp if x is not None and abs(x) <= 10.0))
    rec['recover'] = '|'.join(recovering_adducts(g['precursor_mz'].to_numpy(float),
                                                 g['ionization_mode'].tolist(), tmass, 10.0)) if tmass else ''
    if truth is None or tmass is None:
        rec['stage'] = classify(False, False, False, None, tol, False, False, False)
        return rec
    hidden = std_ik14(tsmi) in (ex14 or set())
    first, frame = candidate_frame(g, G['lib'], G['idx'], G['tau'], h.exclude_rows.get(mid), ex14, G['w'],
                                   G['analogs'], h.exclude_lib_ik.get(mid))
    rec['n_frame'] = len(frame)
    hit = np.array([identity(s) == truth for s in frame['smiles']], bool)
    in_frame = bool(hit.any())
    in_pool_own = False
    if not in_frame:
        pool = G['idx'].query(tmass, 2.0)
        in_pool_own = any(identity(s) == truth for s in pool['smiles'])
        rec['stage'] = classify(True, False, hidden, rec['mol_ppm'], tol, in_pool_own, False, False)
        rec['in_pool_own'] = in_pool_own
        return rec
    t = int(np.flatnonzero(hit)[0])
    rec['rule_rank'] = t
    rec['in_coconut'] = float(frame['in_coconut'].iat[t])
    probs = G['enc'].get((variant, seed, mid))
    if probs is not None:
        from casmi.ltr import encoder_features
        enc = encoder_features(frame.attrs['fps'][frame['fp_row'].to_numpy()], probs)['enc_cos']
        rec['enc_rank'] = int((np.asarray(enc) > enc[t]).sum())
    sel, k = select_rows(frame, probs, *G['select']) if G['select'] else (frame, G['k'])
    k = min(k, G['k'])
    sel_hit = np.array([identity(s) == truth for s in sel['smiles'].iloc[:k]], bool)
    selected = bool(sel_hit.any())
    rec['k'] = k
    excluded = truth in (h.exclude_ident.get(mid) or set())
    rec['stage'] = classify(True, True, hidden, rec['mol_ppm'], tol, True, selected, excluded)
    return rec


def _safe(task):
    try:
        return process(task)
    except Exception as exc:   # noqa: BLE001
        import traceback
        return {'key': ':'.join(map(str, task)), 'stage': 'error', 'error': f'{exc!r}\n{traceback.format_exc()}'}


def diagnose(a):
    from casmi.analogs import AnalogIndex
    from casmi.candidates import CandidateIndex
    from casmi.library import SpectralLibrary
    from casmi.ranker import RankWeights
    from casmi.validation import Holdout, load_enc_pred
    rec = pd.read_parquet(a.rec)
    classes = [c for c in a.classes.split(',') if c]
    want = rec[rec['cname'].isin(classes) & (rec['bucket'] == 'absent')].copy()
    tasks = []
    for k in want['key']:
        v, s, m = k.split(':', 2)
        tasks.append((v, int(s), m))
    holdouts, groups, enc = {}, {}, {}
    for spec in a.spec:
        v, _, rest = spec.partition('=')
        hp, _, ep = rest.partition(':')
        seeds = sorted({s for vv, s, _ in tasks if vv == v})
        for s in seeds:
            h = Holdout.load(f'{hp}{s}')
            holdouts[(v, s)] = h
            for m, g in h.queries.groupby('molecule_id', sort=False):
                groups[(v, s, m)] = g
            for (ss, m), p in load_enc_pred([f'{ep}/s{s}.parquet']).items():
                enc[(v, ss, m)] = p
    G.update(holdouts=holdouts, groups=groups, enc=enc, lib=SpectralLibrary.load(a.library, mmap=True),
             idx=CandidateIndex(a.candidates), analogs=AnalogIndex.load(a.analogs, mmap=True),
             w=RankWeights.parse(a.weights), tau=a.tau, k=a.k,
             select=tuple(int(x) for x in a.select.split(',')) if a.select else None)
    if G['select']:
        G['select'] = (G['select'][0], G['select'][1], bool(G['select'][2]))
    print(f'{len(tasks)} absent molecules of {classes}', flush=True)
    t0, out = time.time(), []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_safe, tasks, chunksize=1), 1):
            out.append(r)
            if i % 100 == 0:
                print(f'  {i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    d = pd.DataFrame(out)
    errs = d[d['stage'] == 'error']
    if len(errs):
        print(f'ERRORS {len(errs)}:', errs['error'].head(3).tolist(), flush=True)
    keep = ['key', 'cname', 'stratum', 'mode', 'has_mh_ce', 'n_ce']
    d = d.merge(want[[c for c in keep if c in want.columns and (c == 'key' or c not in d.columns)]], on='key',
                how='left')
    d['ce'] = ce_bucket(d.get('has_mh_ce'), d.get('n_ce'), len(d))
    return d, rec, classes


def summarise(d: pd.DataFrame, rec: pd.DataFrame, classes) -> dict:
    tot = rec[rec['cname'].isin(classes)].groupby(['cname', 'stratum']).size()
    res = {'n_absent': int(len(d)), 'stages': STAGES,
           'by_class_stratum': stage_table(d, ['cname', 'stratum']),
           'by_stratum': stage_table(d, ['stratum']),
           'by_stratum_adducts': stage_table(d[d['stratum'].isin(['nohit_pos', 'nohit_both'])], ['stratum', 'adducts']),
           'by_stratum_ce': stage_table(d[d['stratum'].isin(['nohit_pos', 'nohit_both'])], ['stratum', 'ce']),
           'totals': {f'{c} / {s}': int(n) for (c, s), n in tot.items()}}
    # share of ALL molecules of the class/stratum lost at each stage
    lost = {}
    for (c, s), g in d.groupby(['cname', 'stratum']):
        n = int(tot.get((c, s), 0))
        vc = g['stage'].value_counts()
        lost[f'{c} / {s}'] = {'n_all': n, **{st: float(vc.get(st, 0)) / n for st in STAGES if n and vc.get(st, 0)}}
    res['lost_share_of_all'] = lost
    ow = d[d['stage'] == 'a_outside_window']
    if len(ow):
        x = ow['mol_ppm'].abs()
        res['outside_window'] = {
            'n': int(len(ow)), 'abs_ppm_quantiles': {q: float(x.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            'ppm_bins': {str(b): int(n) for b, n in
                         pd.cut(x, [0, 10, 20, 50, 100, 500, 1000, 1e9]).value_counts().sort_index().items()},
            'some_spectrum_in_tol': float((ow['n_spec_in_tol'] > 0).mean()),
            'recover': pd.Series([r for v in ow['recover'] for r in (v.split('|') if v else ['none'])])
            .value_counts().to_dict(),
            'recover_any': float((ow['recover'] != '').mean())}
        for c in ('instrument_type', 'ingest_lib', 'source', 'library'):
            if c in ow.columns:
                res['outside_window'][c] = ow[c].value_counts().head(12).to_dict()
        res['outside_window']['by_stratum_recover'] = {
            s: pd.Series([r for v in g['recover'] for r in (v.split('|') if v else ['none'])]).value_counts().to_dict()
            for s, g in ow.groupby('stratum')}
    sc = d[d['stage'] == 'b_selection_cut']
    if len(sc):
        res['selection_cut'] = {'n': int(len(sc)), 'by_stratum': {}}
        for s, g in sc.groupby('stratum'):
            r = {'n': int(len(g))}
            for c in ('n_frame', 'rule_rank', 'enc_rank'):
                if c in g:
                    r[c] = {q: float(g[c].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
            if 'in_coconut' in g:
                r['in_coconut'] = float((g['in_coconut'] > 0).mean())
            for cap in (1000, 1500, 2000, 3000):
                r[f'rule_rank_lt_{cap}'] = float((g['rule_rank'] < cap).mean())
            if 'enc_rank' in g:
                for cap in (500, 1000, 2000):
                    r[f'enc_rank_lt_{cap}'] = float((g['enc_rank'] < cap).mean())
            res['selection_cut']['by_stratum'][s] = r
    return res


def masscheck(a) -> dict:
    """Does the outside-window loss exist where the hidden test comes from? (1) repairs of the harness's outside-
    window truths (diagnose rows); (2) per-molecule spread of the labelled neutral masses in the visible test (no
    truth needed); (3) precursor error vs the formula on the in-domain timsTOF library rows (enveda-np-examples,
    enveda-180), after the V3 electron fix, against the public libraries."""
    from casmi.chem import formula_mass, neutral_mass
    from casmi.data import OFFSET_LIBS_V3, iter_spectra
    res = {}
    d = pd.read_parquet(a.rows)
    ow = d[d['stage'] == 'a_outside_window']
    fl = pd.DataFrame([rescue_flags(p, n) for p, n in zip(ow['mol_ppm'], ow['n_spec_in_tol'])], index=ow.index)
    ow = ow.join(fl)
    res['outside_window_rescue'] = {
        ' / '.join(map(str, k)): {'n': int(len(g)), 'union': float(g['union'].mean()), 'wide20': float(g['wide'].mean()),
                                  'either': float(g['either'].mean())}
        for k, g in ow.groupby(['cname', 'stratum'])}
    res['outside_window_rescue']['all'] = {'n': int(len(ow)), 'union': float(ow['union'].mean()),
                                           'wide20': float(ow['wide'].mean()), 'either': float(ow['either'].mean())}
    t = pd.read_parquet(a.test)
    sp, modes = [], []
    for _, g in t.groupby('molecule_id', sort=False):
        ms = [neutral_mass(p, ad) for p, ad in zip(g['precursor_mz'], g['adduct'])]
        sp.append(spread_ppm(ms))
        m = set(g['ionization_mode'].astype(str).str.lower())
        modes.append('both' if len(m) > 1 else next(iter(m)))
    sp = pd.Series(sp)
    res['test_visible'] = {'n_mol': int(len(sp)), 'spread_ppm_q': {q: float(sp.quantile(q)) for q in (0.5, 0.9, 0.99)},
                           'spread_gt10': float((sp > 10).mean()), 'spread_gt20': float((sp > 20).mean()),
                           'modes': pd.Series(modes).value_counts().to_dict(),
                           'adducts': t['adduct'].value_counts().head(8).to_dict()}
    cols = ['precursor_mz', 'adduct', 'ionization_mode', 'molecular_formula', 'ingest_lib']
    acc = {}
    for b in iter_spectra(a.train, cols, offset_libs=OFFSET_LIBS_V3):
        b = b[b['adduct'].isin(list(ADDUCT_DELTA))]
        fm = b['molecular_formula'].map(formula_mass)
        nm = b['precursor_mz'] - b['adduct'].map(ADDUCT_DELTA)
        ppm = ((nm - fm) / fm * 1e6).to_numpy(float)
        lib = np.where(b['ingest_lib'].isin(['enveda-np-examples', 'enveda-180']), b['ingest_lib'], 'public')
        for name in np.unique(lib):
            x = np.abs(ppm[(lib == name) & np.isfinite(ppm)])
            r = acc.setdefault(str(name), {'n': 0, 'gt5': 0, 'gt10': 0, 'gt20': 0, 'sample': []})
            r['n'] += len(x)
            for k, thr in (('gt5', 5), ('gt10', 10), ('gt20', 20)):
                r[k] += int((x > thr).sum())
            r['sample'].extend(x[:2000].tolist())
    res['train_precursor_abs_ppm'] = {k: {'n': v['n'], 'gt5': v['gt5'] / max(v['n'], 1), 'gt10': v['gt10'] / max(v['n'], 1),
                                          'gt20': v['gt20'] / max(v['n'], 1),
                                          'q50_sample': float(np.median(v['sample'])) if v['sample'] else None}
                                      for k, v in acc.items()}
    return res


W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
GUARDS = ('v31:c1', 'v2h:c1', 'v2h:c2')


def _mols(d: str, fam: str) -> pd.DataFrame:
    m = pd.read_parquet(Path(d) / 'molecules.parquet')
    m['key'] = fam + ':' + m['seed'].astype(int).astype(str) + ':' + m['molecule_id'].astype(str)
    c = pd.read_parquet(Path(d) / 'cands.parquet', columns=['seed', 'molecule_id', 'is_truth'])
    hit = c.groupby(['seed', 'molecule_id'])['is_truth'].any().rename('truth_scored').reset_index()
    return m.merge(hit, on=['seed', 'molecule_id'], how='left').fillna({'truth_scored': False})


def measure(a) -> dict:
    """Fix (switch on) against control (switch off), both partial single-mode re-exports spliced over the production
    exports and scored by the same out-of-fold models (ltr_union_cv.py --train-topn <production> --folds-from-train).
    Per class: MRR and paired cluster bootstrap; v3.2 with the class-weighted bootstrap on all seeds, 0-2 and 3-4;
    correct leaders lost / gained; recall of the truth in the scored rows; rows and worker seconds per molecule."""
    from casmi.lbstats import class_weighted_bootstrap
    from casmi.validation import CLASS_KEYS_V31, paired_bootstrap
    cv = {n: json.loads(Path(p).read_text()) for n, p in (('ref', a.ref_cv), ('ctrl', a.ctrl_cv), ('fix', a.fix_cv))}
    rr = {n: v['rr'] for n, v in cv.items()}
    base = pd.concat([_mols(d, f) for f, d in (s.split('=', 1) for s in a.base)], ignore_index=True)
    ctrl = pd.concat([_mols(d, f) for f, d in (s.split('=', 1) for s in a.ctrl)], ignore_index=True)
    fix = pd.concat([_mols(d, f) for f, d in (s.split('=', 1) for s in a.fix)], ignore_index=True)
    base['cname'] = base['key'].str.split(':').str[0] + ':' + base['cls'].map(lambda c: CLASS_KEYS_V31.get(int(c), str(c)))
    cname = dict(zip(base['key'], base['cname']))
    cluster = {k: (t if isinstance(t, str) else k) for k, t in zip(base['key'], base['truth'])}
    seed = {k: int(k.split(':')[1]) for k in cname}
    single = set(ctrl['key'])
    res = {'n_single': len(single), 'n_all': len(cname), 'by_class': {}, 'v32': {}, 'args': vars(a)}
    for c in sorted(set(cname.values())):
        keys = [k for k in cname if cname[k] == c and k in rr['fix'] and k in rr['ctrl']]
        sk = [k for k in keys if k in single]
        r = {'n': len(keys), 'n_single': len(sk),
             **{f'mrr_{n}': float(np.mean([rr[n][k] for k in keys if k in rr[n]])) for n in rr},
             'fix_vs_ctrl': paired_bootstrap({k: rr['ctrl'][k] for k in keys}, {k: rr['fix'][k] for k in keys},
                                             clusters=cluster),
             'ctrl_vs_ref': paired_bootstrap({k: rr['ref'][k] for k in keys if k in rr['ref']},
                                             {k: rr['ctrl'][k] for k in keys if k in rr['ref']}, clusters=cluster),
             'leaders': leader_changes({k: rr['ctrl'][k] for k in keys}, {k: rr['fix'][k] for k in keys})}
        for tag, ss in (('s02', (0, 1, 2)), ('s34', (3, 4))):
            kk = [k for k in keys if seed[k] in ss]
            r[f'fix_vs_ctrl_{tag}'] = paired_bootstrap({k: rr['ctrl'][k] for k in kk}, {k: rr['fix'][k] for k in kk},
                                                       clusters=cluster)
        cs = ctrl.set_index('key').reindex(sk)
        fs = fix.set_index('key').reindex(sk)
        if len(sk):
            r['recall_single_ctrl'] = float(cs['truth_scored'].mean())
            r['recall_single_fix'] = float(fs['truth_scored'].mean())
            r['recall_fix_vs_ctrl'] = paired_bootstrap(dict(zip(sk, cs['truth_scored'].astype(float))),
                                                       dict(zip(sk, fs['truth_scored'].astype(float))), clusters=cluster)
            r['rows_single_ctrl'] = float(cs['n_cands'].mean())
            r['rows_single_fix'] = float(fs['n_cands'].mean())
            if 't_proc' in cs:
                r['t_single_ctrl'] = float(cs['t_proc'].mean())
                r['t_single_fix'] = float(fs['t_proc'].mean())
        res['by_class'][c] = r
    for tag, ss in (('all', (0, 1, 2, 3, 4)), ('s02', (0, 1, 2)), ('s34', (3, 4))):
        ka = {k: rr['ctrl'][k] for k in rr['ctrl'] if k in rr['fix'] and seed.get(k) in ss}
        kb = {k: rr['fix'][k] for k in ka}
        res['v32'][tag] = {'fix_vs_ctrl': class_weighted_bootstrap(ka, kb, cname, W_V32, clusters=cluster),
                           'ctrl_vs_ref': class_weighted_bootstrap({k: rr['ref'][k] for k in ka if k in rr['ref']},
                                                                   {k: ka[k] for k in ka if k in rr['ref']}, cname,
                                                                   W_V32, clusters=cluster)}
    res['rows_time_all_single'] = {'rows_ctrl': float(ctrl['n_cands'].mean()), 'rows_fix': float(fix['n_cands'].mean()),
                                   't_ctrl': float(ctrl['t_proc'].mean()) if 't_proc' in ctrl else None,
                                   't_fix': float(fix['t_proc'].mean()) if 't_proc' in fix else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('measure')
    r.add_argument('--ref-cv', required=True)
    r.add_argument('--ctrl-cv', required=True)
    r.add_argument('--fix-cv', required=True)
    r.add_argument('--base', nargs='+', required=True, help='family=production export dir')
    r.add_argument('--ctrl', nargs='+', required=True, help='family=partial export, switch off')
    r.add_argument('--fix', nargs='+', required=True, help='family=partial export, switch on')
    r.add_argument('--out', required=True)
    q = sub.add_parser('masscheck')
    q.add_argument('--rows', required=True)
    q.add_argument('--test', default='data/test.parquet')
    q.add_argument('--train', default='data/train.parquet')
    q.add_argument('--out', required=True)
    p = sub.add_parser('diagnose')
    p.add_argument('--rec', required=True)
    p.add_argument('--spec', nargs='+', required=True, help='variant=holdout_prefix:enc_pred_dir')
    p.add_argument('--classes', default='v2h:c2,v31:c2p,v31:c2q')
    p.add_argument('--select', default='500,800,1')
    p.add_argument('--k', type=int, default=800)
    p.add_argument('--library', default='data/artifacts/library')
    p.add_argument('--candidates', default='data/artifacts/candidates.parquet')
    p.add_argument('--analogs', default='data/artifacts/analogs_val')
    p.add_argument('--weights', default='pop=1,coconut=0,lib=2,analog=100')
    p.add_argument('--tau', type=float, default=0.8)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', required=True)
    p.add_argument('--rows-out', required=True)
    a = ap.parse_args()
    if a.cmd in ('masscheck', 'measure'):
        if Path(a.out).exists():
            sys.exit(f'{a.out} exists; refusing to overwrite')
        res = masscheck(a) if a.cmd == 'masscheck' else measure(a)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res, indent=1, default=str))
        return
    for f in (a.out, a.rows_out):
        if Path(f).exists():
            sys.exit(f'{f} exists; refusing to overwrite')
    d, rec, classes = diagnose(a)
    Path(a.rows_out).parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(a.rows_out, index=False)
    res = summarise(d[d['stage'] != 'error'], rec, classes)
    res['args'] = vars(a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ('n_absent', 'by_stratum', 'lost_share_of_all')}, indent=1, default=str))
    for k in ('outside_window', 'selection_cut', 'by_stratum_adducts', 'by_stratum_ce'):
        if k in res:
            print(k, json.dumps(res[k], indent=1, default=str))
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
