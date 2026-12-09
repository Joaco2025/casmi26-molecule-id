"""Local three-scenario holdout that mimics the hidden test's novelty classes.

Class 1: enveda-np-examples spectra (timsTOF) queried while the structure's other-library spectra stay in the library.
Class 2: natural products with every reference spectrum hidden; the structure stays in the candidate pool.
Class 3: as class 2, and the structure is also removed from the pool and from the ranker output. Optionally
  (`c3_neighbour_tanimoto`) every library structure with Morgan Tanimoto >= t to the truth is hidden as well.
Class 2b (cls == 4, timsTOF): structures whose library rows are ALL enveda-180 (timsTOF-only); every row of the
  structure is hidden, the structure stays in the pool. Disjoint from classes 1-3, drawn after them.

`exclude_lib_ik[mid]` lists the identities an analog index must ignore for that molecule (classes 2, 2b, 3: the
truth; class 3 also its neighbours; class 1: none).

Known biases (read before tuning anything on this harness):
- Every class-2/3 truth is a train structure and a COCONUT entry, so `in_train` is a perfect label leak and
  `in_coconut` is always true for the answer. Never feed `in_train` to a ranker; treat gains from `in_coconut`
  weights as optimistic (real class-2 answers are not guaranteed to be in COCONUT).
- Class-2/3 queries come from Orbitrap/QTOF libraries, class 1 from timsTOF; the hidden test is all timsTOF.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.chem import ADDUCT_DELTA
from casmi.data import iter_spectra
from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
from casmi.metric import identity, mrr_at_k, std_ik14

TEST_COLUMNS = ['ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct', 'ionization_mode',
                'instrument_type', 'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
                'collision_energy_orig_units']
MASS_RANGE = (157.0, 1159.0)
MAX_SPECTRA = 3


@dataclass
class Holdout:
    queries: pd.DataFrame
    exclude_rows: dict = field(default_factory=dict)
    exclude_ik14: dict = field(default_factory=dict)
    exclude_ident: dict = field(default_factory=dict)
    exclude_lib_ik: dict = field(default_factory=dict)

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.queries.to_parquet(path / 'queries.parquet', index=False)
        (path / 'exclusions.json').write_text(json.dumps({
            'rows': {k: [int(x) for x in v] for k, v in self.exclude_rows.items()},
            'ik14': {k: sorted(v) for k, v in self.exclude_ik14.items()},
            'ident': {k: sorted(v) for k, v in self.exclude_ident.items()},
            'lib_ik': {k: sorted(v) for k, v in self.exclude_lib_ik.items()}}))

    @classmethod
    def load(cls, path) -> 'Holdout':
        path = Path(path)
        ex = json.loads((path / 'exclusions.json').read_text())
        return cls(pd.read_parquet(path / 'queries.parquet'),
                   {k: np.asarray(v, np.int64) for k, v in ex['rows'].items()},
                   {k: set(v) for k, v in ex['ik14'].items()},
                   {k: set(v) for k, v in ex['ident'].items()},
                   {k: set(v) for k, v in ex.get('lib_ik', {}).items()})


def _pick(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Up to MAX_SPECTRA rows, one per adduct first, in a seeded order."""
    rows = rows.iloc[rng.permutation(len(rows))]
    first = rows.drop_duplicates('adduct')
    rest = rows.drop(first.index)
    return pd.concat([first, rest]).head(MAX_SPECTRA)


def build_holdout(meta: pd.DataFrame, train_path: str, np_iks: set, n_per_class: int = 200,
                  seed: int = 0, n_c2b: int = 0, lib_fps=None, c3_neighbour_tanimoto=None) -> Holdout:
    """lib_fps = (iks, fps) with fps (n, 32) packed Morgan; required when c3_neighbour_tanimoto is given."""
    if c3_neighbour_tanimoto is not None and lib_fps is None:
        raise ValueError('c3_neighbour_tanimoto requires lib_fps')
    rng = np.random.default_rng(seed)
    eligible = meta[meta['adduct'].isin(ADDUCT_DELTA.keys()) & meta['struct_mass'].between(*MASS_RANGE)]
    np_lib = eligible[eligible['ingest_lib'] == 'enveda-np-examples']
    c1_iks = sorted(np_lib['ik'].unique())
    pool = sorted((set(eligible['ik']) & set(np_iks)) - set(c1_iks))
    pool = [pool[i] for i in rng.permutation(len(pool))]
    plan = [(1, ik) for ik in c1_iks] + [(2, ik) for ik in pool[:n_per_class]] + \
           [(3, ik) for ik in pool[n_per_class:2 * n_per_class]]

    by_ik = meta.groupby('ik')['row'].apply(np.asarray)
    if lib_fps is not None:
        fp_iks, fps = np.asarray(lib_fps[0]).astype(str), np.asarray(lib_fps[1])
        fp_index = {ik: i for i, ik in enumerate(fp_iks)}
    picks, h = [], Holdout(queries=pd.DataFrame())
    counters = {1: 0, 2: 0, 3: 0, 4: 0}

    def run(steps):
        for cls, ik in steps:
            mid = f'h{cls}_{counters[cls]:04d}'
            counters[cls] += 1
            src_rows = np_lib[np_lib['ik'] == ik] if cls == 1 else eligible[eligible['ik'] == ik]
            chosen = _pick(src_rows, rng)
            picks.append(chosen.assign(molecule_id=mid, cls=cls))
            if cls == 1:
                h.exclude_rows[mid] = np_lib.loc[np_lib['ik'] == ik, 'row'].to_numpy(np.int64)
                h.exclude_lib_ik[mid] = set()
                continue
            h.exclude_rows[mid] = by_ik[ik].astype(np.int64)
            h.exclude_lib_ik[mid] = {str(ik)}
            if cls == 3:
                h.exclude_ik14[mid] = {std_ik14(chosen['smiles'].iat[0])}
                h.exclude_ident[mid] = {ik}
                if c3_neighbour_tanimoto is not None:
                    q = fps[fp_index[ik]] if ik in fp_index else morgan_packed([chosen['smiles'].iat[0]])[0]
                    sim = tanimoto_one_to_many(q, fps)
                    near = {str(n) for n in fp_iks[sim >= c3_neighbour_tanimoto]} | {str(ik)}
                    h.exclude_lib_ik[mid] = near
                    rows = [by_ik[n] for n in sorted(near) if n in by_ik.index]
                    h.exclude_rows[mid] = np.unique(np.concatenate(rows)).astype(np.int64)

    run(plan)
    if n_c2b > 0:  # drawn after the v1 plan so the class 1-3 picks are identical to phase 1
        not_env = set(meta.loc[meta['ingest_lib'] != 'enveda-180', 'ik'])
        used = {ik for _, ik in plan}
        cand = sorted(set(eligible['ik']) - not_env - used)
        cand = [cand[i] for i in rng.permutation(len(cand))]
        run([(4, ik) for ik in cand[:n_c2b]])
    picks = pd.concat(picks, ignore_index=True)

    wanted = set(picks['src'])
    raw = pd.concat([b[b.index.isin(wanted)] for b in iter_spectra(train_path, TEST_COLUMNS + ['ingest_lib'])])
    raw = raw.drop(columns=['ingest_lib'])
    q = picks[['src', 'molecule_id', 'cls', 'smiles']].rename(columns={'smiles': 'truth_smiles'})
    q = q.join(raw, on='src').drop(columns=['src'])
    q.insert(1, 'spectrum_id', [f'{m}_s{i}' for i, m in enumerate(q['molecule_id'])])
    h.queries = q.reset_index(drop=True)
    return h


CLASS_KEYS = {1: 'c1', 2: 'c2', 3: 'c3', 4: 'c2b'}
LB_WEIGHTS = {'c1': 0.16, 'c2b': 0.45, 'c3': 0.39}


def reciprocal_ranks(ranked: dict, truth: dict, k: int = 25) -> dict:
    """Per-molecule reciprocal rank of the truth identity within the top k (0.0 when absent)."""
    out = {}
    for mid, answer in truth.items():
        key = identity(answer)
        rr = 0.0
        for pos, smi in enumerate(ranked.get(mid, [])[:k], 1):
            if key is not None and identity(smi) == key:
                rr = 1.0 / pos
                break
        out[mid] = rr
    return out


def evaluate(ranked: dict, holdout: Holdout) -> dict:
    truth = holdout.queries.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
    out = {}
    rr = reciprocal_ranks(ranked, truth['smi'].to_dict())
    for c, key in CLASS_KEYS.items():
        t = truth[truth['cls'] == c]['smi'].to_dict()
        if c != 4:
            out[f'mrr_{key}'] = mrr_at_k(ranked, t) if t else 0.0
    out['mrr_mean'] = float(np.mean([out['mrr_c1'], out['mrr_c2'], out['mrr_c3']]))
    out['n'] = int(len(truth))
    for c, key in CLASS_KEYS.items():
        vals = [rr[m] for m in truth.index[truth['cls'] == c]]
        if c == 4:
            out['mrr_c2b'] = float(np.mean(vals)) if vals else 0.0
        out[f'recall25_{key}'] = float(np.mean([v > 0 for v in vals])) if vals else 0.0
    out['mrr_mean_b'] = float(np.mean([out['mrr_c1'], out['mrr_c2b'], out['mrr_c3']]))
    out['mrr_lb_est'] = float(sum(w * out[f'mrr_{k}'] for k, w in LB_WEIGHTS.items()))
    c2p = [rr[m] for m in truth.index[truth['cls'] == 5]]
    if c2p:   # harness v3 (class 2'): extra metrics only, the v2 keys above are unchanged
        out['mrr_c2p'] = float(np.mean(c2p))
        out['recall25_c2p'] = float(np.mean([v > 0 for v in c2p]))
        out['mrr_lb_est_v3'] = float(sum(w * out[f'mrr_{k}'] for k, w in LB_WEIGHTS_V3.items()))
    c2q = [rr[m] for m in truth.index[truth['cls'] == 6]]
    if c2q:   # harness v3.1 (class 2'': truth only in PubChem)
        out['mrr_c2q'] = float(np.mean(c2q))
        out['recall25_c2q'] = float(np.mean([v > 0 for v in c2q]))
        if c2p:
            out['mrr_lb_est_v31'] = float(sum(w * out[f'mrr_{k}'] for k, w in LB_WEIGHTS_V31.items()))
    out['rr'] = rr
    return out


def honest_variant(h: Holdout, fp_iks: np.ndarray, fps: np.ndarray, threshold: float = 0.85,
                   lib_meta: pd.DataFrame = None) -> Holdout:
    """Copy of `h` where every class 2/3/4 truth also hides its library neighbours (Morgan Tanimoto >= threshold).

    The neighbours join `exclude_lib_ik` (analog index) and, when `lib_meta` (columns row, ik) is given, all their
    library rows join `exclude_rows`. Class 1 and the pool exclusions (`exclude_ik14`, `exclude_ident`) are untouched.
    Idempotent: exclusions only grow by union."""
    fp_iks = np.asarray(fp_iks).astype(str)
    by_ik = lib_meta.groupby('ik')['row'].apply(np.asarray) if lib_meta is not None else None
    out = Holdout(queries=h.queries, exclude_rows=dict(h.exclude_rows),
                  exclude_ik14={k: set(v) for k, v in h.exclude_ik14.items()},
                  exclude_ident={k: set(v) for k, v in h.exclude_ident.items()},
                  exclude_lib_ik={k: set(v) for k, v in h.exclude_lib_ik.items()})
    truth = h.queries.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
    for mid, cls, smi in truth.itertuples():
        if int(cls) == 1:
            continue
        sim = tanimoto_one_to_many(morgan_packed([smi])[0], fps)
        near = out.exclude_lib_ik.get(mid, set()) | {str(n) for n in fp_iks[sim >= threshold]}
        out.exclude_lib_ik[mid] = near
        if by_ik is not None:
            rows = [np.asarray(out.exclude_rows.get(mid, []), np.int64)] + [by_ik[n] for n in sorted(near) if n in by_ik.index]
            out.exclude_rows[mid] = np.unique(np.concatenate(rows)).astype(np.int64)
    return out


def paired_bootstrap(rr_a: dict, rr_b: dict, n: int = 2000, seed: int = 0, clusters: dict = None) -> dict:
    """Mean per-molecule difference (b - a) over common molecules, with a 95% percentile bootstrap CI.

    With `clusters` (key -> cluster id) whole clusters are resampled and each replicate averages over the molecules
    of the chosen clusters (keys missing from `clusters` are their own cluster)."""
    common = sorted(set(rr_a) & set(rr_b))
    if not common:
        return {'diff': 0.0, 'lo': 0.0, 'hi': 0.0}
    d = np.array([rr_b[m] - rr_a[m] for m in common])
    if clusters is None:
        idx = np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))
        means = d[idx].mean(axis=1)
    else:
        _, inv = np.unique([str(clusters.get(m, m)) for m in common], return_inverse=True)
        tot, cnt = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
        idx = np.random.default_rng(seed).integers(0, len(tot), size=(n, len(tot)))
        means = tot[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {'diff': float(d.mean()), 'lo': float(lo), 'hi': float(hi)}


def paired_bootstrap_by_class(rr_a: dict, rr_b: dict, classes: dict, n: int = 2000, seed: int = 0,
                              clusters: dict = None) -> dict:
    """paired_bootstrap restricted to each class; `classes` maps a molecule key to its class key (c1, c2, c3, c2b)."""
    out = {}
    for key in sorted(set(classes.values())):
        mols = {m for m, c in classes.items() if c == key}
        a = {m: v for m, v in rr_a.items() if m in mols}
        b = {m: v for m, v in rr_b.items() if m in mols}
        out[key] = {**paired_bootstrap(a, b, n=n, seed=seed, clusters=clusters), 'n': len(set(a) & set(b))}
    return out


def seed_of(path) -> int:
    """Seed of a holdout dir named ..._s<seed> (0 when absent)."""
    import re
    m = re.search(r'_s(\d+)/?$', str(path))
    return int(m.group(1)) if m else 0


def load_enc_pred(paths) -> dict:
    """{(seed, molecule_id): probs float32 (2048,)} from predict_encoder.py parquets; the seed is read from the
    `source` path (.../holdout_v2_s<seed>/queries.parquet), so one prediction serves both variants of that seed.
    The stored float16 values are cast to float32, exactly as the LTR training rows and infer.py see them."""
    import pyarrow.parquet as pq
    out = {}
    for path in paths:
        t = pq.read_table(path)
        probs = t.column('probs').combine_chunks()
        width = len(probs.values) // len(probs) if len(probs) else 0
        mat = probs.values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(probs), width)
        for src, mid, p in zip(t.column('source').to_pylist(), t.column('molecule_id').to_pylist(), mat):
            key = (seed_of(Path(src).parent), mid)
            if key in out:
                raise ValueError(f'duplicate prediction for seed {key[0]} molecule {mid}')
            out[key] = p
    return out


# ------------------------------------------------------------------------------------------------ harness v3
# Class 2' (cls == 5): a natural-product structure with every reference spectrum hidden (as class 2), drawn so that the
# truth's popularity percentile in its 10 ppm pool window and its nearest-library Tanimoto follow the distribution of
# COCONUT structures WITHOUT public spectra (the real class 2; reports/diagnose_test_vs_harness.md). Spectra per
# molecule follow the hidden test (1-16, mean ~3.75) and Enveda np-examples queries get the electron correction.
CLASS_KEYS_V3 = {**CLASS_KEYS, 5: 'c2p'}
LB_WEIGHTS_V3 = {'c1': 0.14, 'c2p': 0.27, 'c3': 0.59}
PCT_EDGES_V3 = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0001)
TANI_EDGES_V3 = (0.0, 0.5, 0.7, 1.01)   # >= 0.85 neighbours are hidden by the honest variant: one top bin from 0.7
MAX_SPECTRA_V3 = 16
SPECTRA_MEAN_V3 = 3.75


def sample_n_spectra(rng: np.random.Generator, mean: float = SPECTRA_MEAN_V3, max_n: int = MAX_SPECTRA_V3) -> int:
    """Spectra per molecule: 1 + Poisson(mean - 1), capped at max_n (hidden test: 1-16, ~1500 spectra / 400)."""
    return int(min(max_n, 1 + rng.poisson(mean - 1)))


def window_pop_percentile(mass: np.ndarray, pop: np.ndarray, i: int, ppm: float = 10.0) -> float:
    """Share of the pool rows within +-ppm of mass[i] (mass sorted) whose popularity is strictly below pop[i]."""
    lo = np.searchsorted(mass, mass[i] * (1 - ppm * 1e-6), 'left')
    hi = np.searchsorted(mass, mass[i] * (1 + ppm * 1e-6), 'right')
    return float((np.asarray(pop[lo:hi]) < pop[i]).mean())


def pop_bin(pct: float, tani: float) -> tuple:
    """(popularity-percentile bin, nearest-library-Tanimoto bin) on the v3 grid."""
    p = int(np.clip(np.digitize(pct, PCT_EDGES_V3) - 1, 0, len(PCT_EDGES_V3) - 2))
    t = int(np.clip(np.digitize(tani, TANI_EDGES_V3) - 1, 0, len(TANI_EDGES_V3) - 2))
    return p, t


def stratified_sample(cands: dict, probs: dict, n: int, rng: np.random.Generator) -> list:
    """n distinct keys of `cands` (key -> bin) with bin shares following `probs` (bin -> p): largest-remainder
    allocation, uniform within a bin; bins short of keys give their shortfall to the remaining keys of the bins with
    the highest target share (then any key). Deterministic for a given rng state."""
    by_bin = {}
    for k in sorted(cands):
        by_bin.setdefault(cands[k], []).append(k)
    bins = sorted(probs, key=lambda b: (-probs[b], b))
    total = sum(probs.values())
    raw = {b: n * probs[b] / total for b in bins}
    alloc = {b: int(np.floor(raw[b])) for b in bins}
    for b in sorted(bins, key=lambda b: (-(raw[b] - alloc[b]), b))[:n - sum(alloc.values())]:
        alloc[b] += 1
    out, left = [], {}
    for b in bins:
        keys = by_bin.get(b, [])
        perm = [keys[i] for i in rng.permutation(len(keys))]
        out += perm[:alloc[b]]
        left[b] = perm[alloc[b]:]
    short = n - len(out)
    for b in bins:
        if short <= 0:
            break
        take = left[b][:short]
        out += take
        short -= len(take)
    if short > 0:
        chosen = set(out)
        rest = [k for k in sorted(cands) if k not in chosen]
        out += [rest[i] for i in rng.permutation(len(rest))[:short]]
    return out


def _pick_k(rows: pd.DataFrame, rng: np.random.Generator, k: int) -> pd.DataFrame:
    """Up to k rows, one per adduct first, in a seeded order (_pick with a per-molecule size)."""
    rows = rows.iloc[rng.permutation(len(rows))]
    first = rows.drop_duplicates('adduct')
    rest = rows.drop(first.index)
    return pd.concat([first, rest]).head(k)


def build_holdout_v3(meta: pd.DataFrame, train_path: str, np_iks: set, c2p_bins: dict, target_probs: dict,
                     n_c2p: int = 200, n_c3: int = 200, seed: int = 0, avoid_iks=(), lib_fps=None,
                     c3_neighbour_tanimoto=None, offset_libs=None, c2q_bins=None, target_probs_q=None,
                     n_c2q: int = 0, include_c1: bool = True) -> Holdout:
    """Harness v3: class 1 as build_holdout (all enveda-np-examples structures), class 3 drawn uniformly from the
    natural-product structures (as v2), class 2' (cls 5) drawn by stratified_sample from `c2p_bins` (identity -> bin
    of its popularity percentile / nearest-library Tanimoto) with bin shares `target_probs`. Class 3 and 2' never
    use `avoid_iks` (e.g. every v2 truth, so the v2-trained rankers are out of sample) and are disjoint. Spectra per
    molecule: sample_n_spectra. Apply honest_variant afterwards for the >= 0.85 neighbour hiding."""
    from casmi.data import OFFSET_LIBS_V3
    offset_libs = OFFSET_LIBS_V3 if offset_libs is None else offset_libs
    if c3_neighbour_tanimoto is not None and lib_fps is None:
        raise ValueError('c3_neighbour_tanimoto requires lib_fps')
    rng = np.random.default_rng(seed)
    avoid = set(avoid_iks)
    eligible = meta[meta['adduct'].isin(ADDUCT_DELTA.keys()) & meta['struct_mass'].between(*MASS_RANGE)]
    np_lib = eligible[eligible['ingest_lib'] == 'enveda-np-examples']
    c1_iks = sorted(np_lib['ik'].unique())
    pool = sorted((set(eligible['ik']) & set(np_iks)) - set(c1_iks) - avoid)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    c3_iks = pool[:n_c3]
    cands = {ik: b for ik, b in c2p_bins.items() if ik in set(pool[n_c3:])}
    c2p_iks = stratified_sample(cands, target_probs, min(n_c2p, len(cands)), rng)
    # include_c1=False: extra class-2'-only holdouts (ranker training data); c1 truths still never become c2'/c3
    plan = ([(1, ik) for ik in c1_iks] if include_c1 else []) + [(3, ik) for ik in c3_iks] + [(5, ik) for ik in c2p_iks]

    by_ik = meta.groupby('ik')['row'].apply(np.asarray)
    if lib_fps is not None:
        fp_iks, fps = np.asarray(lib_fps[0]).astype(str), np.asarray(lib_fps[1])
        fp_index = {ik: i for i, ik in enumerate(fp_iks)}
    picks, h = [], Holdout(queries=pd.DataFrame())
    counters = {1: 0, 3: 0, 5: 0}
    for cls, ik in plan:
        mid = f'h{cls}_{counters[cls]:04d}'
        counters[cls] += 1
        src_rows = np_lib[np_lib['ik'] == ik] if cls == 1 else eligible[eligible['ik'] == ik]
        chosen = _pick_k(src_rows, rng, sample_n_spectra(rng))
        picks.append(chosen.assign(molecule_id=mid, cls=cls))
        if cls == 1:
            h.exclude_rows[mid] = np_lib.loc[np_lib['ik'] == ik, 'row'].to_numpy(np.int64)
            h.exclude_lib_ik[mid] = set()
            continue
        h.exclude_rows[mid] = by_ik[ik].astype(np.int64)
        h.exclude_lib_ik[mid] = {str(ik)}
        if cls == 3:
            h.exclude_ik14[mid] = {std_ik14(chosen['smiles'].iat[0])}
            h.exclude_ident[mid] = {ik}
            if c3_neighbour_tanimoto is not None:
                q = fps[fp_index[ik]] if ik in fp_index else morgan_packed([chosen['smiles'].iat[0]])[0]
                sim = tanimoto_one_to_many(q, fps)
                near = {str(n) for n in fp_iks[sim >= c3_neighbour_tanimoto]} | {str(ik)}
                h.exclude_lib_ik[mid] = near
                rows = [by_ik[n] for n in sorted(near) if n in by_ik.index]
                h.exclude_rows[mid] = np.unique(np.concatenate(rows)).astype(np.int64)
    if n_c2q > 0:   # v3.1 class 2'' (cls 6): own rng, so classes 1/3/5 are identical to the v3 holdout of this seed
        rng6 = np.random.default_rng([seed, 6])
        used = set(c1_iks) | set(c3_iks) | set(c2p_iks) | avoid
        ok = set(eligible['ik'])
        cands_q = {ik: b for ik, b in (c2q_bins or {}).items() if ik in ok and ik not in used}
        for i, ik in enumerate(stratified_sample(cands_q, target_probs_q, min(n_c2q, len(cands_q)), rng6)):
            mid = f'h6_{i:04d}'
            chosen = _pick_k(eligible[eligible['ik'] == ik], rng6, sample_n_spectra(rng6))
            picks.append(chosen.assign(molecule_id=mid, cls=6))
            h.exclude_rows[mid] = by_ik[ik].astype(np.int64)
            h.exclude_lib_ik[mid] = {str(ik)}
    picks = pd.concat(picks, ignore_index=True)
    wanted = set(picks['src'])
    raw = pd.concat([b[b.index.isin(wanted)] for b in
                     iter_spectra(train_path, TEST_COLUMNS + ['ingest_lib'], offset_libs=offset_libs)])
    raw = raw.drop(columns=['ingest_lib'])
    q = picks[['src', 'molecule_id', 'cls', 'smiles']].rename(columns={'smiles': 'truth_smiles'})
    q = q.join(raw, on='src').drop(columns=['src'])
    q.insert(1, 'spectrum_id', [f'{m}_s{i}' for i, m in enumerate(q['molecule_id'])])
    h.queries = q.reset_index(drop=True)
    return h


# ----------------------------------------------------------------------------------------------- harness v3.1
# Class 2'' (cls 6): a train structure that is in PubChem but NOT in COCONUT, all its spectra hidden, drawn to the
# popularity / library-neighbour bins of PubChem-only structures without public spectra. Such a truth is outside
# COCONUT U train for real, so on a pool without PubChem (the reduced pool) it must be unreachable:
# reduced_pool_variant hides it from the pool there, as class 3.
CLASS_KEYS_V31 = {**CLASS_KEYS_V3, 6: 'c2q'}
# Solved exactly from the 3 public-LB submissions on holdout_v31 (reports/harness_v3.md, section v3.1): 3 points,
# 3 free weights (c3 = 0 for every config), so the fit has no residual by construction; rounded to 2 decimals.
LB_WEIGHTS_V31 = {'c1': 0.13, 'c2p': 0.35, 'c2q': 0.19, 'c3': 0.33}


def reduced_pool_variant(h: Holdout) -> Holdout:
    """Copy of `h` whose class-6 truths are also removed from the candidate pool (exclude_ik14 / exclude_ident),
    for evaluations on a pool without PubChem. Other classes and exclusions are untouched."""
    out = Holdout(queries=h.queries, exclude_rows=dict(h.exclude_rows),
                  exclude_ik14={k: set(v) for k, v in h.exclude_ik14.items()},
                  exclude_ident={k: set(v) for k, v in h.exclude_ident.items()},
                  exclude_lib_ik={k: set(v) for k, v in h.exclude_lib_ik.items()})
    truth = h.queries.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
    for mid, cls, smi in truth.itertuples():
        if int(cls) == 6:
            out.exclude_ik14[mid] = out.exclude_ik14.get(mid, set()) | {std_ik14(smi)}
            out.exclude_ident[mid] = out.exclude_ident.get(mid, set()) | {identity(smi)}
    return out


# ------------------------------------------------------------------------------- in-domain class-2 panel ("np2")
def np_class2_variant(h: Holdout, lib_meta: pd.DataFrame, cls: int = 2) -> Holdout:
    """In-domain class-2 panel: ONLY the class-1 molecules of `h` (enveda-np-examples: the one labelled set of
    timsTOF natural-product spectra), turned into class 2: every library row of the truth is hidden (all libraries,
    not just its enveda-np-examples rows) and the truth is marked for the analog index; it stays in the pool.

    This is the panel the public notebooks report (250 natural products, all their spectra removed), so numbers on
    it compare directly with theirs. Known bias: these truths are popular, so popularity features look better here
    than on the hidden test. `lib_meta`: columns row, ik. Molecule ids are kept (encoder predictions stay valid);
    `cls` is the class written to the queries (2 by default, so honest_variant treats them as class 2)."""
    by_ik = lib_meta.groupby('ik')['row'].apply(np.asarray)
    row_ik = lib_meta.set_index('row')['ik']
    q = h.queries[h.queries['cls'] == 1].reset_index(drop=True)
    out = Holdout(queries=q.assign(cls=cls))
    for mid in q['molecule_id'].unique():
        own = np.asarray(h.exclude_rows.get(mid, []), np.int64)
        iks = {str(i) for i in row_ik.reindex(own).dropna().unique()}
        if not iks:
            raise ValueError(f'{mid}: no library row identifies its truth')
        out.exclude_rows[mid] = np.unique(np.concatenate([by_ik[i] for i in sorted(iks)])).astype(np.int64)
        out.exclude_lib_ik[mid] = iks
    return out
