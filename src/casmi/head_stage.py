"""Head stage of inference: a small second-stage model on the HEAD (first K identities) of the ranker's list, run
after the ICEBERG stage (reports/lessons/head_rerank_2026-11-30.md, head_stage_candidate_2026-11-30.md).

Inputs per molecule: the ranker dump of casmi.gen_rank._dump_head (raw ranker order, scores and, when
gen_rank.DUMP_FEATURES is set, the production feature columns + formula of the dumped rows) and the ICEBERG scores
of casmi.iceberg_stage. The head is the first K identities of the raw ranker order, exactly as scripts/head_rerank.py
cuts it out of fold (first SHORTLIST rows, rows without identity skipped, best row per identity). Its features are
the production features, rank / score gaps inside the head, ICEBERG raw / z / rank / coverage inside the head,
Tanimoto to the leader and candidate-minus-leader differences (build_features; equal to head_rerank.head_features +
pair_diffs on the same columns, tested). A LightGBM lambdarank model scores the head rows; conf = best non-leader
score minus leader score, and the leader changes only when conf > threshold (head.json).

Rules for the rest of the list (both measured out of fold on top of the fused ICEBERG order):
  lead     the submitted list (after the ICEBERG stage) is kept; only the picked identity moves to rank 1
  reorder  the head is re-ordered by the model (leader kept unless conf > threshold), the rest of the submitted list
           below it in its order
Nothing here knows truth; lightgbm is imported only by load_model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SHORTLIST, MAX_OUT = 60, 25
Z_COLS = ['lib_cos', 'enc_cos', 'fs_score', 'pop', 'analog_score']
# candidate minus leader (for the leader: leader minus rank 2); head_rerank.PAIR_COLS without GLACIER, curated
# flags and APRIOR (not in the kernel)
PAIR_COLS = ['cv', 'lib_cos', 'analog_score', 'nb_tani_max', 'nb_mcos_max', 'pop', 'log_nsid', 'log_npmid',
             'in_pool', 'enc_cos', 'enc_tani', 'fs_score', 'fs_int', 'fs_excess', 'fs_decoy',
             'mass_err_ppm', 'is_generated', 'gen_depth', 'ice', 'ice_z']
# GLACIER (v2 head stage, [M+H]+ only): differences built only when the head carries a gla column
GLA_PAIR_COLS = ['gla', 'gla_z']
# isomer judge (casmi.judge, measurement only: reports/lessons/judge_in_head_2026-12-01.md): built only when the head
# carries a judge column, which the kernel never gives today
JUDGE_PAIR_COLS = ['judge', 'judge_z']
SIGNALS = ('ice', 'gla', 'judge')
RULES = ('lead', 'reorder')


# ------------------------------------------------------------------ features (head_rerank.head_features + pair_diffs)
def _z_within(x: pd.Series, m: pd.Series) -> pd.Series:
    """Within-molecule z-score over finite values (NaN stays NaN; a constant group gives 0)."""
    g = x.groupby(m)
    mu, sd = g.transform('mean'), g.transform('std', ddof=0)
    return ((x - mu) / sd.where(sd > 1e-12)).where(x.notna()).fillna(0.0).where(x.notna())


def head_features(h: pd.DataFrame, K: int) -> pd.DataFrame:
    """Head rows (pos < K, sorted by m, pos) plus the within-head features. Needs m, pos, cv; uses ice, formula,
    smiles, mass_err_ppm and the Z_COLS when present."""
    f = h[h['pos'] < K].sort_values(['m', 'pos'], kind='stable').reset_index(drop=True)
    g = f.groupby('m', sort=False)
    f['hrank'] = f['pos'] + 1
    f['is_leader'] = (f['pos'] == 0).astype(int)
    f['n_head'] = g['pos'].transform('size')
    lead = g['cv'].transform('first')
    f['gap_lead'] = lead - f['cv']
    f['gap_next'] = f['cv'] - g['cv'].shift(-1)
    f['gap_prev'] = g['cv'].shift(1) - f['cv']
    f['cv_z'] = _z_within(f['cv'], f['m'])
    e = np.exp(f['cv'] - g['cv'].transform('max'))
    f['cv_soft'] = e / e.groupby(f['m']).transform('sum')
    for sig in SIGNALS:   # ICEBERG, and GLACIER when present: raw, coverage, z and rank inside the head
        if sig not in f.columns:
            continue
        x = f[sig].astype(float)
        f[f'{sig}_cov'] = x.notna().astype(int)
        f[f'{sig}_ncov'] = f[f'{sig}_cov'].groupby(f['m']).transform('sum')
        f[f'{sig}_z'] = _z_within(x, f['m'])
        f[f'{sig}_hrank'] = x.groupby(f['m']).rank(ascending=False, method='min')
    for c in Z_COLS:
        if c in f.columns:
            f[f'{c}_hz'] = _z_within(f[c].astype(float), f['m'])
    if 'mass_err_ppm' in f.columns:
        # one value per (molecule, formula), rounded to 0.01 ppm: the decimals mark where the mass came from
        # (reports/lessons/mass_leak_2026-11-30.md), so same-formula rows are made exactly equal
        f['mass_err_raw'] = f['mass_err_ppm']
        if 'formula' in f.columns:
            key = f['formula'].fillna(f['smiles'] if 'smiles' in f.columns else '?')
            f['mass_err_ppm'] = f['mass_err_ppm'].groupby([f['m'], key]).transform('first')
        f['mass_err_ppm'] = f['mass_err_ppm'].round(2)
    if 'formula' in f.columns:
        lf = g['formula'].transform('first')
        f['same_formula_lead'] = (f['formula'] == lf).astype(int)
        f['n_same_formula_head'] = f.groupby(['m', 'formula'], sort=False)['pos'].transform('size')
    return f


def pair_diffs(f: pd.DataFrame, cols=PAIR_COLS) -> pd.DataFrame:
    """d_<c> = candidate minus leader; for the leader, leader minus rank 2 (NaN when the head has one row)."""
    out = f.copy()
    g = out.groupby('m', sort=False)
    for c in cols:
        if c not in out.columns:
            continue
        x = out[c].astype(float)
        lead = x.groupby(out['m']).transform('first')
        second = x.where(out['pos'] == 1).groupby(out['m']).transform('max')
        has2 = g['pos'].transform('size') > 1
        out[f'd_{c}'] = np.where(out['pos'] == 0, np.where(has2, lead - second, np.nan), x - lead)
    return out


_GEN = None


def _fp(smi):
    global _GEN
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return None if mol is None else _GEN.GetFingerprint(mol)


def tani_ref(h: pd.DataFrame) -> np.ndarray:
    """Morgan (r2, 2048) Tanimoto of every head row to its reference: the leader, and for the leader the rank-2 row
    (as scripts/head_rerank.py build). h sorted by m, pos; NaN when a side does not parse or has no reference."""
    from rdkit import DataStructs
    fps = {s: _fp(s) for s in h['smiles'].dropna().unique()}
    lead = h.groupby('m')['smiles'].transform('first')
    second = h['smiles'].where(h['pos'] == 1).groupby(h['m']).transform('first')
    ref = lead.where(h['pos'] > 0, second)
    out = []
    for a, b in zip(h['smiles'], ref):
        fa, fb = fps.get(a), fps.get(b) if isinstance(b, str) else None
        out.append(DataStructs.TanimotoSimilarity(fa, fb) if fa is not None and fb is not None else np.nan)
    return np.asarray(out, float)


def build_features(h: pd.DataFrame, K: int) -> pd.DataFrame:
    """Every head feature of the rows of h (columns m, pos, cv, smiles + production / formula / ice when present);
    tani_ref is computed unless h already carries it (the out-of-fold build)."""
    f = head_features(h, K)
    if 'tani_ref' not in f.columns:
        f['tani_ref'] = tani_ref(f)
    return pair_diffs(f, PAIR_COLS + GLA_PAIR_COLS + JUDGE_PAIR_COLS)


# ------------------------------------------------------------------ decision
def pick_and_conf(gid, pos, s, n_mol):
    """Best non-leader row (by s) of every molecule (one per molecule, first by pos) and conf = s(best non-leader) -
    s(leader) (-inf with one row). Same as scripts/head_rerank.pick_and_conf."""
    s, pos, gid = np.asarray(s, float), np.asarray(pos), np.asarray(gid)
    nl = np.where(pos > 0, s, -np.inf)
    best = pd.Series(nl).groupby(gid).transform('max').to_numpy()
    pick = (pos > 0) & (nl == best)
    pick &= ~pd.Series(pick).groupby(gid).cumsum().gt(1).to_numpy()
    conf = np.full(n_mol, -np.inf)
    lead = np.full(n_mol, np.nan)
    lead[gid[pos == 0]] = s[pos == 0]
    conf[gid[pick]] = s[pick] - lead[gid[pick]]
    return pick, conf


def head_order(pos, s, change: bool, pick) -> list:
    """Head positions of one molecule in the new order: the picked row first when `change`, else the leader first;
    the others by s (descending; ties by pos)."""
    pos, s = np.asarray(pos), np.asarray(s, float).copy()
    key = s.copy()
    if change:
        key[np.asarray(pick, bool)] = np.inf
    else:
        key[pos == 0] = np.inf
    return [int(pos[i]) for i in np.lexsort((pos, -key))]


def final_list(current: list, head_items: list, order: list, conf: float, threshold: float, rule: str,
               key=lambda x: x) -> list:
    """New list of one molecule. current: the submitted list (its first item is the head leader); head_items: the
    head in ranker order (head_items[p] for position p); order: head positions in the model's order with the
    leader-change rule applied (head_order). lead: current kept, the new leader (order[0]) moved to rank 1 when
    conf > threshold. reorder: head in `order`, then the rest of current. key maps an item to its identity."""
    if rule not in RULES:
        raise ValueError(f'unknown rule {rule}')
    n = len(current)
    if rule == 'lead':
        if not (conf > threshold) or order[0] == 0:
            return list(current)
        new = head_items[order[0]]
        k = key(new)
        return ([new] + [x for x in current if key(x) != k])[:max(n, 1)]
    head = [head_items[p] for p in order]
    ks = {key(x) for x in head}
    return (head + [x for x in current if key(x) not in ks])[:max(n, len(head))]


# ------------------------------------------------------------------ config / model
def read_config(directory):
    """head.json of a head-stage dir ({"K", "threshold", "rule", "model", "features"}; files relative to the dir),
    with absolute paths and the feature list, or None when absent, unreadable, or its model / features missing."""
    d = Path(directory)
    try:
        cfg = json.loads((d / 'head.json').read_text())
        if not isinstance(cfg, dict):
            return None
        model = d / cfg.get('model', 'model.txt')
        feats = json.loads((d / cfg.get('features', 'features.json')).read_text())['features']
        if not model.is_file() or not feats or cfg.get('rule', 'lead') not in RULES:
            return None
        return {'K': 10, 'rule': 'lead', **cfg, 'threshold': float(cfg['threshold']), 'model_path': str(model),
                'feature_list': list(feats)}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def dump_columns(cfg) -> list:
    """Production columns the ranker dump must carry for this head model (features that are not built here)."""
    built = {'hrank', 'is_leader', 'n_head', 'gap_lead', 'gap_next', 'gap_prev', 'cv_z', 'cv_soft', 'cv', 'tani_ref',
             'same_formula_lead', 'n_same_formula_head', 'mass_err_raw'}
    out = []
    for c in cfg['feature_list']:
        if c in built or c.startswith(('ice', 'gla', 'd_')) or c.endswith('_hz'):
            continue
        out.append(c)
    for c in PAIR_COLS + Z_COLS + ['mass_err_ppm']:   # inputs of d_ / _hz / the mass sanitising
        if c not in ('cv', 'ice', 'ice_z') and c not in out:
            out.append(c)
    return out


def load_model(cfg):
    import lightgbm as lgb
    return lgb.Booster(model_file=cfg['model_path'])


def needs_glacier(cfg) -> bool:
    """The model of this config uses GLACIER columns (head.json signals, written by head_stage_oof.py train)."""
    return 'gla' in (cfg.get('signals') or [])


def fallback_config(directory, cfg):
    """read_config of the fallback sub-directory named by cfg (the v1 ICEBERG-only model shipped next to the v2 one),
    or None when there is none, it is unreadable, or it needs GLACIER too."""
    sub = cfg.get('fallback')
    if not sub:
        return None
    fb = read_config(Path(directory) / str(sub))
    return fb if fb is not None and not needs_glacier(fb) else None


def glacier_frame(records, K: int, identity=None) -> pd.DataFrame:
    """cands.parquet of scripts/glacier_score.py for the HEAD rows only (first K identities of every dump record
    without a library prefix, base_rank = head position): GLACIER scores exactly the rows the head model sees."""
    rows = []
    for r in records:
        if r.get('first'):
            continue
        h = head_rows(r, {}, K, identity=identity)
        rows += [{'seed': 0, 'molecule_id': r['molecule_id'], 'smiles': s, 'base_rank': int(p)}
                 for s, p in zip(h['smiles'], h['pos'])]
    return pd.DataFrame(rows, columns=['seed', 'molecule_id', 'smiles', 'base_rank'])


def _scores_of(frame, column) -> dict:
    out = {}
    if frame is not None and len(frame):
        for mid, g in frame.groupby('molecule_id', sort=False):
            out[str(mid)] = dict(zip(g['smiles'], g[column].astype(float)))
    return out


# ------------------------------------------------------------------ inference
def head_rows(rec: dict, ice: dict, K: int, m: int = 0, identity=None, gla=None) -> pd.DataFrame:
    """Head of one dump record: first K identities of its first SHORTLIST rows (ranker order), with pos, cv (the
    ranker score), formula, the dumped feature columns, ice (ICEBERG score of that smiles, NaN if missing) and,
    when `gla` is given (v2 stage), gla (GLACIER score, NaN if missing)."""
    if identity is None:
        from casmi.metric import identity
    smiles, score = list(rec['smiles']), list(rec['score'])
    feat, formula = rec.get('feat') or {}, rec.get('formula')
    seen, idx, ids = set(), [], []
    for i, s in enumerate(smiles[:SHORTLIST]):
        k = identity(s)
        if k is None or k in seen:
            continue
        seen.add(k)
        idx.append(i)
        ids.append(k)
        if len(idx) == K:
            break
    d = {'m': m, 'pos': np.arange(len(idx)), 'smiles': [smiles[i] for i in idx], 'ident': ids,
         'cv': np.array([score[i] for i in idx], float)}
    if formula is not None:
        d['formula'] = [formula[i] for i in idx]
    for c, v in feat.items():
        d[c] = np.array([np.nan if v[i] is None else v[i] for i in idx], float)
    d['ice'] = np.array([ice.get(smiles[i], np.nan) for i in idx], float)
    if gla is not None:
        d['gla'] = np.array([gla.get(smiles[i], np.nan) for i in idx], float)
    return pd.DataFrame(d)


def apply_stage(sub: pd.DataFrame, records, ice_scores: pd.DataFrame, cfg: dict, model, column: str = 'ice_ent',
                identity=None, gla_scores=None, gla_column: str = 'gla_ent'):
    """(new submission, stats). Every molecule with a dump record whose head leader is the first item of its
    submitted list (lock_first ICEBERG order or the ranker order) is decided by the model; the others are left
    alone (mismatch). Records with a library prefix are skipped (the head is defined without one). A model that
    needs GLACIER (needs_glacier) gets gla from gla_scores (NaN where GLACIER did not score, e.g. no [M+H]+
    spectrum); without gla_scores it raises: the caller falls back to the ICEBERG-only model."""
    if identity is None:
        from casmi.metric import identity
    K, thr, rule = int(cfg.get('K', 10)), float(cfg['threshold']), cfg.get('rule', 'lead')
    feats = list(cfg['feature_list'])
    use_gla = needs_glacier(cfg)
    if use_gla and gla_scores is None:
        raise ValueError('this head model needs GLACIER scores')
    ice = _scores_of(ice_scores, column)
    gla = _scores_of(gla_scores, gla_column) if use_gla else {}
    pos_of = {str(m): i for i, m in enumerate(sub['molecule_id'])}
    stats = {'molecules': 0, 'leader_changes': 0, 'lists_changed': 0, 'ranks_moved': 0, 'mismatch': 0,
             'prefixed': 0, 'no_features': 0, 'with_ice': 0}
    if use_gla:
        stats['with_gla'] = 0
    heads, keep = [], []
    for r in records:
        i = pos_of.get(str(r['molecule_id']))
        if i is None:
            continue
        if r.get('first'):
            stats['prefixed'] += 1
            continue
        if not r.get('feat'):
            stats['no_features'] += 1
            continue
        h = head_rows(r, ice.get(str(r['molecule_id']), {}), K, m=len(keep), identity=identity,
                      gla=gla.get(str(r['molecule_id']), {}) if use_gla else None)
        current = str(sub['smiles'].iat[i]).split(';')
        if len(h) == 0 or identity(current[0]) != h['ident'].iat[0]:
            stats['mismatch'] += 1
            continue
        heads.append(h)
        keep.append((i, current))
    new = sub.copy()
    if not heads:
        return new, stats
    f = build_features(pd.concat(heads, ignore_index=True), K)
    missing = [c for c in feats if c not in f.columns]
    if missing:
        raise ValueError(f'head features missing at inference: {missing[:5]}')
    s = model.predict(f[feats].to_numpy(float))
    gid, pos = f['m'].to_numpy(), f['pos'].to_numpy()
    pick, conf = pick_and_conf(gid, pos, s, len(keep))
    col = new.columns.get_loc('smiles')
    for m, idx in pd.Series(np.arange(len(f))).groupby(gid, sort=True):
        rows = idx.to_numpy()
        i, current = keep[m]
        stats['molecules'] += 1
        stats['with_ice'] += int(f['ice_cov'].to_numpy()[rows].sum() > 0)
        if use_gla:
            stats['with_gla'] += int(f['gla_cov'].to_numpy()[rows].sum() > 0)
        ch = bool(conf[m] > thr)
        order = head_order(pos[rows], s[rows], ch, pick[rows])
        items = f['smiles'].to_numpy()[rows].tolist()
        out = final_list(current, items, order, float(conf[m]), thr, rule, key=identity)
        if out != current:
            stats['lists_changed'] += 1
            stats['leader_changes'] += int(identity(out[0]) != identity(current[0]))
            stats['ranks_moved'] += sum(a != b for a, b in zip(out, current)) + abs(len(out) - len(current))
            new.iat[i, col] = ';'.join(out)
    return new, stats
