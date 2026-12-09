"""Learned ranking over pool + generated candidates (the 'G' models of reports/fase3_ltr_gen.md).

`generated_rows` turns a molecule's top-K pool rows (rule order, with enc_tani) into generated-candidate rows with
the exact layout of the training rows (scripts/build_ltr_dataset_gen.py uses this function); `ltr_gen_order` scores
pool + generated rows with an LTRModel and returns the submission order. Never imports lightgbm at module level.
"""
import os

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import formula_mass
from casmi.generate import PARENT_KINDS, candidate_rows
from casmi.metric import identity
from casmi.ranker import molecule_mass

GEN_FEATURES = ['is_generated', 'gen_depth', 'gen_parent_tani', 'gen_parent_rank', 'gen_parent_kind', 'gen_score',
                'gen_rank']
DN_FEATURES = ['gen_source', 'dn_lp']   # second generated source (de novo decoder); edits: gen_source 0
# Candidate selection of the model in use (casmi.select.select_rows args: n_rule, n_total, coco) or None for the
# plain rule-order cut. Set from the environment (CASMI_SELECT="500,800,1") or assigned by the loader of a model
# whose directory carries select.json; it must match the selection the model's training rows were built with.
SELECT = (lambda s: (int(s[0]), int(s[1]), bool(int(s[2]))) if len(s) == 3 else None)(
    os.environ.get('CASMI_SELECT', '').split(','))
MOL_COLS = ['nb_n', 'nb_mcos_max', 'nb_mcos_mean', 'n_pool', 'is_pos', 'n_spectra', 'adduct_code']
POOL_ONLY_NAN = ['pop', 'log_nsid', 'log_npmid', 'in_coconut', 'rule_score']
N_RULE, N_ENC, N_ANALOG, N_FORMULAS = 10, 5, 10, 3
# ICEBERG stage (casmi.iceberg_stage): when set to a directory, score_order appends one JSON line per molecule with
# the gated library prefix and the first DUMP_ROWS scored rows in ranker order (+ scores) to <dir>/dump_<pid>.jsonl.
# The forked ranking workers inherit it. None = no dump (default).
DUMP_DIR = os.environ.get("CASMI_ICEBERG_DUMP") or None
DUMP_ROWS = 60
# Head stage (casmi.head_stage): when set to a list of columns, every dump record also carries 'feat' ({column: values
# of the dumped rows}, columns absent from the frame skipped) and 'formula'. None = the plain four-key record (default).
DUMP_FEATURES = None


def _formula(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return CalcMolFormula(m) if m is not None else None


def select_parents(smiles, enc_tani, skip, n_rule=N_RULE, n_enc=N_ENC):
    """(smiles, rank, kind): the first n_rule rows not skipped, then the n_enc best by enc_tani among the rest."""
    smiles = list(smiles)
    ok = ~np.asarray(skip, bool) if skip is not None else np.ones(len(smiles), bool)
    pos = np.flatnonzero(ok)
    rule = list(pos[:n_rule])
    enc = np.asarray(enc_tani, float)
    by_enc = [i for i in pos[np.argsort(-enc[pos], kind='stable')] if i not in rule][:n_enc]
    return ([smiles[i] for i in rule + by_enc], [float(i) for i in rule + by_enc],
            [PARENT_KINDS['rule']] * len(rule) + [PARENT_KINDS['enc']] * len(by_enc))


def parents_and_targets(head: pd.DataFrame, neigh: pd.DataFrame, skip=None):
    """(parents, ranks, kinds, target formulas, {pool smiles: formula}) of one molecule, as generated_rows uses them:
    rule + enc parents from `head`, then the spectral analogs; targets = first N_FORMULAS pool formulas of the
    parents, then of the remaining pool rows."""
    ps, pr, pk = select_parents(head['smiles'], head['enc_tani'], skip)
    na = neigh['smiles'].tolist()[:N_ANALOG]
    ps, pr, pk = ps + na, pr + [-1.0] * len(na), pk + [PARENT_KINDS['analog']] * len(na)
    pool_formula = {s: _formula(s) for s, ip in zip(head['smiles'], head['in_pool']) if ip == 1}
    targets = list(dict.fromkeys([pool_formula[s] for s in ps if s in pool_formula] + list(pool_formula.values())))
    return ps, pr, pk, [f for f in targets if f][:N_FORMULAS], pool_formula


def generated_rows(group, head: pd.DataFrame, neigh: pd.DataFrame, probs, k: int, skip=None,
                   time_budget=5.0, top_n=200, denovo=None) -> pd.DataFrame:
    """Generated rows for one molecule. `head` = its first k pool rows in rule order (columns smiles, in_pool,
    enc_tani, n_same_formula and MOL_COLS); `skip` marks rows that may not be parents (harness exclude_ident);
    `neigh` = spectral analogs (smiles, mcos). `denovo` (smiles, lp, formula: de novo decoder output for this molecule)
    adds rows with gen_source = 1 (edit rows: 0) for structures of a target formula not already in the pool or the edits;
    their parent/depth features are NaN, dn_lp = lp, gen_rank ranks them by gen_score, rule_rank = k + top_n + rank.
    The target formulas are in attrs["targets"]."""
    ps, pr, pk, targets, pool_formula = parents_and_targets(head, neigh, skip)
    out = candidate_rows(ps, pr, pk, targets, probs, neigh['smiles'].tolist(), neigh['mcos'].to_numpy(float),
                         exclude_smiles=head['smiles'].tolist(), time_budget=time_budget, top_n=top_n)
    out['rule_rank'] = float(k) + out['gen_rank']
    out['gen_source'] = 0.0
    out['dn_lp'] = np.nan
    if denovo is not None and len(denovo):
        out = pd.concat([out, denovo_rows(denovo, targets, set(head['smiles']) | set(out['smiles']), probs, neigh,
                                          k + top_n)], ignore_index=True)
    out = finish_rows(out, group, head, pool_formula)
    out.attrs['targets'] = targets
    return out


def finish_rows(out: pd.DataFrame, group, head: pd.DataFrame, pool_formula: dict) -> pd.DataFrame:
    """Row-wise completion of generated rows (any source): molecule-level columns from head's first row, NaN for the
    pool-only features, mass error from the formula, n_same_formula from the head rows of that formula."""
    if len(head) == 0:
        return out.iloc[0:0]
    first = head.iloc[0]
    out = out.copy()
    out['is_generated'] = 1
    out['in_first'] = 0
    out['lib_cos'], out['lib_matched'], out['in_pool'] = 0.0, 0.0, 0.0
    for c in MOL_COLS:
        out[c] = float(first[c])
    for c in POOL_ONLY_NAN:
        out[c] = np.nan
    mass = molecule_mass(group)
    fm = np.array([formula_mass(f) or np.nan for f in out['formula']], float)
    out['mass_err_ppm'] = (fm - mass) / mass * 1e6
    nsf = {}
    for s, n in zip(head['smiles'], head['n_same_formula']):
        f = pool_formula.get(s)
        if f:
            nsf[f] = max(nsf.get(f, 0.0), float(n))
    out['n_same_formula'] = [nsf.get(f, 0.0) for f in out['formula']]
    out['frac_same_formula'] = out['n_same_formula'] / max(float(first['n_pool']), 1.0)
    return out


def pool_gen_frame(frame: pd.DataFrame, neigh, group, k: int, enc_probs, exclude_ident=None, time_budget=5.0,
                   top_n=200, denovo=None) -> pd.DataFrame:
    """Rows a G model scores: the first k rule-ordered pool rows (enc_* added; rows whose identity is in
    `exclude_ident` dropped, harness only) + the generated rows, with the *_rel columns over the whole set.
    attrs['n_gen'] = generated rows. A generated candidate with an excluded identity stays (not from the pool)."""
    from casmi.ltr import add_relative, encoder_features   # lazy: lightgbm only inside the worker
    if SELECT is not None:   # models trained on a casmi.select selection: same rows first, then the usual k cut
        from casmi.select import select_rows, total_for
        n_rule, n_total, coco = SELECT
        total = total_for(group, n_total)
        frame, n_sel = select_rows(frame, enc_probs, n_rule, total, coco)
        if total != n_total:   # single-mode switch (casmi.select.SINGLE_MODE_TOTAL): score the whole selection
            k = max(int(k), int(n_sel))
    head = frame.iloc[:k].copy()
    if enc_probs is not None and len(head):
        fps = frame.attrs['fps']
        enc = encoder_features(fps[head['fp_row'].to_numpy()] if 'fp_row' in head else fps[:len(head)], enc_probs)
    else:
        enc = {'enc_cos': np.zeros(len(head)), 'enc_tani': np.zeros(len(head))}
    head['enc_cos'], head['enc_tani'] = enc['enc_cos'], enc['enc_tani']
    skip = None
    if exclude_ident:
        skip = np.array([identity(s) in exclude_ident for s in head['smiles']], bool)
    gen = generated_rows(group, head, neigh, enc_probs, k, skip, time_budget=time_budget, top_n=top_n, denovo=denovo)
    pool = head[~skip] if skip is not None else head
    pool = pool.assign(is_generated=0, **{c: np.nan for c in GEN_FEATURES[1:] + DN_FEATURES})
    both = pd.concat([pool, gen[[c for c in gen.columns if c in pool.columns]]],
                     ignore_index=True)
    both = add_relative(both.assign(_grp=0), ['_grp'])
    both.attrs = {'n_gen': int(len(gen)), 'targets': gen.attrs.get('targets', [])}
    return both


def order_from_scores(first, both: pd.DataFrame, scores) -> list:
    from casmi.ltr import rerank
    if len(both) == 0:
        return list(first)[:25]
    return rerank(list(first), both, np.asarray(scores, float))


def ltr_gen_order(first, frame: pd.DataFrame, neigh, group, ltr, enc_probs, exclude_ident=None, time_budget=5.0,
                  top_n=200, denovo=None) -> list:
    """Submission order of pool (first ltr.k rule-ordered rows) + generated candidates scored by `ltr`."""
    both = pool_gen_frame(frame, neigh, group, ltr.k, enc_probs, exclude_ident, time_budget, top_n, denovo)
    if len(both) == 0:
        return list(first)[:25]
    return score_order(first, both, group, ltr)


def rank_molecule_gen(group, lib, idx, ltr, enc_probs, tau: float = 0.80, weights=None, analogs=None,
                      exclude_rows=None, exclude_ik14=None, exclude_ident=None, exclude_lib_ik=None,
                      time_budget=5.0, top_n=200, backup=None, denovo=None) -> list:
    """Inference entry point of a G model: candidate_frame -> spectral analogs -> pool + generated rows -> `ltr`.

    Any failure after candidate_frame falls back to `backup` (an LTRModel without GEN features, e.g. ltr_enc) through
    ranker.ltr_order, or to the rule order; a molecule never raises because of the generated path."""
    import logging
    from casmi.ranker import RankWeights, analog_neighbours, assemble, candidate_frame, ltr_order
    weights = weights if weights is not None else RankWeights()
    first, frame = candidate_frame(group, lib, idx, tau, exclude_rows, exclude_ik14, weights, analogs, exclude_lib_ik)
    try:
        if analogs is not None:
            neigh = analog_neighbours(group, analogs, lib, exclude_lib_ik)
        else:
            neigh = pd.DataFrame({'smiles': pd.Series(dtype=object), 'mcos': pd.Series(dtype=float)})
        return ltr_gen_order(first, frame, neigh, group, ltr, enc_probs, exclude_ident, time_budget, top_n, denovo)
    except Exception as exc:   # noqa: BLE001 - a broken generated path must never cost a molecule
        logging.getLogger(__name__).warning('ltr_gen failed (%s: %s): backup order', type(exc).__name__, exc)
        if backup is not None:
            return ltr_order(first, frame, backup, exclude_ident, enc_probs)
        return assemble(first, frame['smiles'].tolist(), exclude_ident)


def denovo_rows(denovo: pd.DataFrame, targets, known_smiles, probs, neigh, rank_offset) -> pd.DataFrame:
    """De novo structures of a target formula that are not in `known_smiles` (pool + edit rows), scored like the edit
    rows; rule_rank = rank_offset + their gen_rank (keeps them after the edit rows in ties)."""
    from casmi.fingerprints import morgan_packed
    from casmi.generate import canonical, formula_counts, score_rows
    want = [formula_counts(t) for t in targets]
    known = {canonical(s) for s in known_smiles}
    rows, seen = [], set()
    for s, lp in zip(denovo['smiles'], denovo['lp']):
        c = canonical(s)
        if c is None or c in known or c in seen:
            continue
        f = _formula(c)
        fc = formula_counts(f) if f else None
        if fc is None or fc not in want:
            continue
        seen.add(c)
        rows.append((c, targets[want.index(fc)], float(lp)))
    dn = pd.DataFrame(rows, columns=['smiles', 'formula', 'dn_lp'])
    for c in ('gen_depth', 'gen_parent_tani', 'gen_parent_rank', 'gen_parent_kind'):
        dn[c] = np.nan
    dn = score_rows(dn, morgan_packed(dn['smiles'].tolist()), probs, neigh['smiles'].tolist(),
                    neigh['mcos'].to_numpy(float))
    dn = dn.sort_values('gen_score', ascending=False, kind='stable').reset_index(drop=True)
    dn['gen_rank'] = np.arange(len(dn), dtype=float)
    dn['gen_source'] = 1.0
    dn['rule_rank'] = float(rank_offset) + dn['gen_rank']
    return dn


def load_denovo(paths, n_max=100):
    """{(seed, molecule_id): DataFrame(smiles, lp, formula)} (best n_max by lp) from generate_candidates.py
    cands.parquet files; {} without paths."""
    if not paths:
        return {}
    d = pd.concat([pd.read_parquet(p, columns=['seed', 'molecule_id', 'smiles', 'lp', 'formula']) for p in paths],
                  ignore_index=True)
    return {(int(s), m): g.sort_values('lp', ascending=False, kind='stable').head(n_max)[['smiles', 'lp', 'formula']]
            .reset_index(drop=True) for (s, m), g in d.groupby(['seed', 'molecule_id'], sort=False)}


def edits_only(both: pd.DataFrame) -> pd.DataFrame:
    """The pool + edit rows of a pool_gen_frame built with a de novo source, *_rel recomputed over that subset
    (equal to pool_gen_frame without `denovo`, given the same edit rows)."""
    from casmi.ltr import _REL_SOURCES, add_relative
    sub = both[both['gen_source'] != 1].drop(columns=[c for c in _REL_SOURCES.values() if c in both.columns])
    out = add_relative(sub.reset_index(drop=True), ['_grp'])
    out.attrs = dict(both.attrs)
    return out


# ---------------------------------------------------------------- two-stage inference with a de novo source (GD)

def gd_payload(frame: pd.DataFrame, both: pd.DataFrame, neigh, group, first, k: int, enc_probs, skip=None) -> dict:
    """What stage C needs to append de novo rows to a molecule's pool + edit rows `both` later, in another process:
    the head columns used by finish_rows, the target formulas, neighbours, first list and the group's mass columns."""
    from casmi.ltr import encoder_features
    head = frame.iloc[:k].copy()
    if enc_probs is not None and len(head):
        fps = frame.attrs['fps']
        head['enc_tani'] = encoder_features(fps[head['fp_row'].to_numpy()] if 'fp_row' in head else fps[:len(head)],
                                            enc_probs)['enc_tani']
    else:
        head['enc_tani'] = np.zeros(len(head))
    _, _, _, targets, pool_formula = parents_and_targets(head, neigh, skip)
    cols = ['precursor_mz', 'adduct', 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities']
    return {'both': both, 'head': head[['smiles', 'in_pool', 'n_same_formula'] + MOL_COLS].reset_index(drop=True),
            'pool_formula': pool_formula, 'targets': targets, 'neigh': neigh.reset_index(drop=True),
            'first': list(first), 'group': group[[c for c in cols if c in group.columns]].reset_index(drop=True),
            'k': int(k)}


def append_denovo(payload: dict, denovo: pd.DataFrame, enc_probs, top_n: int = 200) -> pd.DataFrame:
    """payload['both'] + de novo rows, identical to pool_gen_frame(..., denovo=denovo) given the same edit rows."""
    from casmi.ltr import _REL_SOURCES, add_relative
    both, head = payload['both'], payload['head']
    edits = both.loc[both['is_generated'] == 1, 'smiles']
    dn = denovo_rows(denovo, payload['targets'], set(head['smiles']) | set(edits), enc_probs, payload['neigh'],
                     payload['k'] + top_n)
    dn = finish_rows(dn, payload['group'], head, payload['pool_formula'])
    base = both.drop(columns=[c for c in _REL_SOURCES.values() if c in both.columns])
    base.attrs = {}
    dn = dn[[c for c in dn.columns if c in base.columns]]
    dn.attrs = {}
    out = add_relative(pd.concat([base, dn], ignore_index=True).assign(_grp=0), ['_grp'])
    out.attrs = {'n_gen': int((out['is_generated'] == 1).sum()), 'targets': payload['targets']}
    return out


def stage_a(group, lib, idx, ltr, enc_probs, tau: float = 0.80, weights=None, analogs=None, time_budget=5.0,
            top_n=200, backup=None, gate_lib_cos: float = 0.5, exclude_rows=None, exclude_ik14=None,
            exclude_ident=None, exclude_lib_ik=None):
    """(order with `ltr` on pool + edit rows, payload for the de novo stage or None). The payload exists only when the
    molecule passes the gate (best library cosine < gate_lib_cos: no confident spectral match) and has targets.
    Failures fall back as rank_molecule_gen does (no payload)."""
    import logging
    from casmi.ranker import RankWeights, analog_neighbours, assemble, candidate_frame, ltr_order
    weights = weights if weights is not None else RankWeights()
    first, frame = candidate_frame(group, lib, idx, tau, exclude_rows, exclude_ik14, weights, analogs, exclude_lib_ik)
    try:
        neigh = analog_neighbours(group, analogs, lib, exclude_lib_ik) if analogs is not None else \
            pd.DataFrame({'smiles': pd.Series(dtype=object), 'mcos': pd.Series(dtype=float)})
        both = pool_gen_frame(frame, neigh, group, ltr.k, enc_probs, exclude_ident, time_budget, top_n)
        order = score_order(first, both, group, ltr) if len(both) else list(first)[:25]
        lib_max = float(frame['lib_cos'].max()) if len(frame) else 0.0
        payload = None
        if lib_max < gate_lib_cos and len(both):
            skip = np.array([identity(s) in exclude_ident for s in frame['smiles'].iloc[:ltr.k]], bool) \
                if exclude_ident else None
            payload = gd_payload(frame, both, neigh, group, first, ltr.k, enc_probs, skip)
            if not payload['targets']:
                payload = None
        return order, payload
    except Exception as exc:   # noqa: BLE001
        logging.getLogger(__name__).warning('ltr_gen failed (%s: %s): backup order', type(exc).__name__, exc)
        if backup is not None:
            return ltr_order(first, frame, backup, None, enc_probs), None
        return assemble(first, frame['smiles'].tolist(), None), None


def stage_c(payload: dict, denovo: pd.DataFrame, gd, enc_probs, top_n: int = 200) -> list:
    """Order of pool + edit + de novo rows scored by the GD model `gd`."""
    both = append_denovo(payload, denovo, enc_probs, top_n)
    return score_order(payload['first'], both, payload['group'], gd)


# ---------------------------------------------------------------- in-silico fragmentation features (casmi.fragscore)

_SCORERS = {}


def frag_scorer(frag_cfg: dict):
    """One FragScorer per process and configuration (its LRU caches live in the worker)."""
    import json
    import os
    from casmi.fragscore import FragScorer
    key = (os.getpid(), json.dumps(frag_cfg.get('scorer', {}), sort_keys=True))
    if key not in _SCORERS:
        _SCORERS[key] = FragScorer(**frag_cfg.get('scorer', {}))
    return _SCORERS[key]


def apply_frag(both: pd.DataFrame, group, frag_cfg: dict, topn_model=None, scorer=None) -> pd.DataFrame:
    """`both` + FRAG_BASE features (only on the top frag_cfg['topn'] rows of `topn_model` when both are given, NaN
    elsewhere) + their within-list *_rel / *_rk (add_frag_relative over the scored list)."""
    from casmi.fragscore import FRAG_BASE, FRAG_FEATURES, add_frag_relative
    scorer = scorer if scorer is not None else frag_scorer(frag_cfg)
    df = both.drop(columns=[c for c in FRAG_FEATURES if c in both.columns]).copy()
    smiles = df['smiles'].tolist()
    topn = frag_cfg.get('topn')
    sel = np.ones(len(df), bool)
    if topn and topn_model is not None:
        sc0 = np.asarray(topn_model.predict(both), float)
        sel = np.zeros(len(df), bool)
        sel[np.argsort(-sc0, kind='stable')[:int(topn)]] = True
    vals = np.full((len(df), len(FRAG_BASE)), np.nan)
    if sel.any():
        fr = scorer.score([s for s, k in zip(smiles, sel) if k], group)
        vals[sel] = fr[FRAG_BASE].to_numpy(float)
    df[FRAG_BASE] = vals
    return add_frag_relative(df, ['_grp'])


def _with_judge(df, group, scores, model):
    """Scores after the optional isomer-judge stage (model.judge = its judge.json, casmi.judge_stage); any failure
    keeps the ranker scores, so a molecule never fails because of the judge."""
    cfg = getattr(model, "judge", None)
    if not cfg:
        return scores
    try:
        from casmi.judge_stage import apply_judge
        return apply_judge(df, group, scores, cfg)
    except Exception as exc:   # noqa: BLE001
        import logging
        logging.getLogger(__name__).warning("judge stage failed (%s: %s): ranker order", type(exc).__name__, exc)
        return scores


def _gated_first(first, df, scores, model) -> list:
    """Library prefix after the optional gate of the model (prior.json "prefix"). Without it (or "always") the
    prefix is unchanged. "agree": the prefix is kept only when the ranker's own best row is one of its structures
    (for a molecule without a public spectrum every library hit is a wrong structure, and then the ranker usually
    disagrees); "none": no prefix; a number t: only the prefix structures whose scored row has lib_cos >= t (a
    structure without a scored row is kept). Never raises: any failure returns the prefix as it is."""
    first = list(first)
    pol = (getattr(model, "prior", None) or {}).get("prefix")
    if pol is None or pol == "always" or not first or len(df) == 0:
        return first
    if pol == "none":
        return []
    try:
        s = np.asarray(scores, float)
        ids = [identity(x) for x in first]
        if pol == "agree":
            order = np.lexsort((df["rule_rank"].to_numpy(float), -s))   # the tie-break of casmi.ltr.rerank
            return first if identity(df["smiles"].iat[int(order[0])]) in set(ids) else []
        t = float(pol)
        lc = np.nan_to_num(df["lib_cos"].to_numpy(float))
        seen = {}
        for i in np.flatnonzero(lc > 0):
            key = identity(df["smiles"].iat[int(i)])
            seen[key] = max(seen.get(key, 0.0), float(lc[i]))
        return [x for x, key in zip(first, ids) if seen.get(key, 1.0) >= t]
    except Exception:   # noqa: BLE001 - a gate must never cost a molecule
        return first


PLACEHOLDER = ['C']   # a valid guess that can never be a truth (the pool starts at 150 Da)


def _answered(first, df, scores, model, out) -> list:
    """Partition diagnostic (prior.json "answer_if"): the list `out` is kept only for the molecules of one side of
    a binary property that is computable at inference, and replaced by PLACEHOLDER for the others, so the score of
    the submission is exactly the contribution of that side. "lib_hit" / "no_lib_hit": the molecule has (has not) a
    library hit above tau (`first`, before any prefix gate); "top1_coconut" / "top1_not_coconut": the ranker's best
    row is (is not) a COCONUT member; "top1_generated" / "top1_not_generated": that row is (is not) a generated
    candidate. Several properties joined by "&" must all hold (e.g. "no_lib_hit&top1_coconut" splits the side
    without a library hit). Without the key, or with an unknown part, nothing changes; never raises."""
    pol = (getattr(model, "prior", None) or {}).get("answer_if")
    if not pol:
        return out
    try:
        keep = True
        for part in (p.strip() for p in str(pol).split("&")):
            if part in ("lib_hit", "no_lib_hit"):
                ok = bool(list(first)) == (part == "lib_hit")
            elif part in ("top1_coconut", "top1_not_coconut", "top1_generated", "top1_not_generated"):
                top = int(np.lexsort((df["rule_rank"].to_numpy(float), -np.asarray(scores, float)))[0])
                col = "in_coconut" if "coconut" in part else "is_generated"
                ok = (float(np.nan_to_num(df[col].iat[top])) > 0) == ("_not_" not in part)
            else:
                return out
            keep = keep and ok
    except Exception:   # noqa: BLE001
        return out
    return out if keep else list(PLACEHOLDER)


def _dump_head(gated, df, scores, group, out) -> list:
    """`out` unchanged. With DUMP_DIR set, appends {molecule_id, first, smiles, score} (the first DUMP_ROWS scored rows
    in the tie-break order of casmi.ltr.rerank) for the ICEBERG stage. Never raises; a placeholder list (partition
    diagnostic) is not dumped."""
    if not DUMP_DIR or out == PLACEHOLDER:
        return out
    try:
        import json
        mid = group['molecule_id'].iloc[0]
        s = np.asarray(scores, float)
        order = np.lexsort((df['rule_rank'].to_numpy(float), -s))[:DUMP_ROWS]
        rec = {'molecule_id': str(mid), 'first': [str(x) for x in gated],
               'smiles': [str(x) for x in df['smiles'].to_numpy()[order]], 'score': [float(x) for x in s[order]]}
        if DUMP_FEATURES:   # head stage: production features of the dumped rows (same order as smiles)
            rec['feat'] = {c: [float(x) for x in df[c].to_numpy(float)[order]] for c in DUMP_FEATURES if c in df.columns}
            if 'formula' in df.columns:
                rec['formula'] = [x if isinstance(x, str) else None for x in df['formula'].to_numpy()[order]]
        with open(os.path.join(DUMP_DIR, f'dump_{os.getpid()}.jsonl'), 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
    except Exception:   # noqa: BLE001 - the dump must never cost a molecule
        pass
    return out


def _with_twins(df, model):
    """`df` after the identity-twin evidence merge of the model (model.twins = its twins.json, casmi.twins); `df`
    itself without it. A failure keeps the unmerged rows (logged), so a molecule never fails because of the merge."""
    cfg = getattr(model, 'twins', None)
    if not cfg:
        return df
    try:
        from casmi.twins import merge_molecule
        return merge_molecule(df, cfg)
    except Exception as exc:   # noqa: BLE001
        import logging
        logging.getLogger(__name__).warning('twins merge failed (%s: %s): unmerged rows', type(exc).__name__, exc)
        return df


def score_order(first, both: pd.DataFrame, group, model) -> list:
    """Order of `both` by `model`. A model with .frag (its frag.json) first gets the fragment features (top-N by
    .topn when set); if that step fails the order of the first-stage ranker .topn is returned (else it raises).
    A model with .twins (its twins.json) scores the rows after the identity-twin merge (casmi.twins), applied after
    the fragment stage: the first-stage top-N is chosen on the unmerged rows, as in the exports it was trained on."""
    frag = getattr(model, 'frag', None)
    if not frag:
        both = _with_twins(both, model)
        sc = _with_prior(both, _with_judge(both, group, model.predict(both), model), model)
        gated = _gated_first(first, both, sc, model)
        return _dump_head(gated, both, sc, group, _answered(first, both, sc, model, order_from_scores(gated, both, sc)))
    topn = getattr(model, 'topn', None)
    try:
        df = _with_twins(apply_frag(both, group, frag, topn, getattr(model, 'scorer', None)), model)
        sc = _with_prior(df, _with_judge(df, group, model.predict(df), model), model)
        gated = _gated_first(first, df, sc, model)
        return _dump_head(gated, df, sc, group, _answered(first, df, sc, model, order_from_scores(gated, df, sc)))
    except Exception as exc:   # noqa: BLE001
        import logging
        logging.getLogger(__name__).warning('fragment stage failed (%s: %s): first-stage order', type(exc).__name__, exc)
        if topn is not None:
            return order_from_scores(first, both, topn.predict(both))
        raise


def _with_prior(df, scores, model):
    """Scores after the optional structural prior of the model (model.prior = its prior.json). "coconut_first":
    every COCONUT member of the scored rows goes above every non-member, each group keeping its ranker order (a
    natural-product channel first, the rest of the pool after it). Generated rows are not members."""
    cfg = getattr(model, "prior", None)
    if not cfg:
        return scores
    if cfg.get("generated_boost") and "is_generated" in df:   # z(ranker) + lam * z(is_generated) over the scored rows
        s = np.asarray(scores, float)
        g = (np.nan_to_num(df["is_generated"].to_numpy(float)) > 0).astype(float)
        if s.std() > 0 and g.std() > 0:
            scores = (s - s.mean()) / s.std() + float(cfg["generated_boost"]) * (g - g.mean()) / g.std()
    if not cfg.get("coconut_first"):
        return scores
    s = np.asarray(scores, float)
    member = np.nan_to_num(df["in_coconut"].to_numpy(float)) > 0
    if cfg.get("generated_with_members") and "is_generated" in df:   # generated candidates stay in the first group
        member = member | (np.nan_to_num(df["is_generated"].to_numpy(float)) > 0)
    return np.where(member, s + (s.max() - s.min() + 1.0), s)


def read_prior_config(directory):
    """prior.json of a model dir, or None when absent or unreadable (no structural prior: unchanged behaviour)."""
    import json
    from pathlib import Path
    try:
        cfg = json.loads((Path(directory) / "prior.json").read_text())
        return cfg if isinstance(cfg, dict) else None
    except (OSError, ValueError):
        return None


def read_judge_config(directory):
    """judge.json of a model dir ({"dir", "top", "lam"}; "dir" relative to the model dir) with "dir" made absolute,
    or None when the model has no judge stage (file absent, unreadable, or its judge weights missing)."""
    import json
    from pathlib import Path
    d = Path(directory)
    try:
        cfg = json.loads((d / "judge.json").read_text())
        jd = Path(cfg["dir"])
        jd = jd if jd.is_absolute() else d / jd
        if not (jd / "judge.pt").is_file():
            return None
        return {**cfg, "dir": str(jd)}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_gen_model(directory, loader=None):
    """LTRModel (or `loader(dir)`) with .frag = frag.json and .topn = <dir>/topn_ranker when present (None else)."""
    import json
    from pathlib import Path
    if loader is None:
        from casmi.ltr import LTRModel
        loader = LTRModel.load
    d = Path(directory)
    model = loader(d)
    model.frag = json.loads((d / 'frag.json').read_text()) if (d / 'frag.json').is_file() else None
    model.topn = loader(d / 'topn_ranker') if (d / 'topn_ranker' / 'features.json').is_file() else None
    model.judge = read_judge_config(d)
    model.prior = read_prior_config(d)
    from casmi import sidefeat
    model.side = sidefeat.load(d)             # side.parquet of the model (casmi.sidefeat); absent: deactivated
    from casmi.twins import read_twins_config
    model.twins = read_twins_config(d)        # twins.json (casmi.twins); absent: no identity-twin merge
    return model
