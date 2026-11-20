"""Local three-scenario holdout that mimics the hidden test's novelty classes.

Class 1: enveda-np-examples spectra (timsTOF) queried while the structure's other-library spectra stay in the library.
Class 2: natural products with every reference spectrum hidden; the structure stays in the candidate pool.
Class 3: as class 2, and the structure is also removed from the pool and from the ranker output.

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
from casmi.metric import mrr_at_k, std_ik14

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

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.queries.to_parquet(path / 'queries.parquet', index=False)
        (path / 'exclusions.json').write_text(json.dumps({
            'rows': {k: [int(x) for x in v] for k, v in self.exclude_rows.items()},
            'ik14': {k: sorted(v) for k, v in self.exclude_ik14.items()},
            'ident': {k: sorted(v) for k, v in self.exclude_ident.items()}}))

    @classmethod
    def load(cls, path) -> 'Holdout':
        path = Path(path)
        ex = json.loads((path / 'exclusions.json').read_text())
        return cls(pd.read_parquet(path / 'queries.parquet'),
                   {k: np.asarray(v, np.int64) for k, v in ex['rows'].items()},
                   {k: set(v) for k, v in ex['ik14'].items()},
                   {k: set(v) for k, v in ex['ident'].items()})


def _pick(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Up to MAX_SPECTRA rows, one per adduct first, in a seeded order."""
    rows = rows.iloc[rng.permutation(len(rows))]
    first = rows.drop_duplicates('adduct')
    rest = rows.drop(first.index)
    return pd.concat([first, rest]).head(MAX_SPECTRA)


def build_holdout(meta: pd.DataFrame, train_path: str, np_iks: set, n_per_class: int = 200,
                  seed: int = 0) -> Holdout:
    rng = np.random.default_rng(seed)
    eligible = meta[meta['adduct'].isin(ADDUCT_DELTA.keys()) & meta['struct_mass'].between(*MASS_RANGE)]
    np_lib = eligible[eligible['ingest_lib'] == 'enveda-np-examples']
    c1_iks = sorted(np_lib['ik'].unique())
    pool = sorted((set(eligible['ik']) & set(np_iks)) - set(c1_iks))
    pool = [pool[i] for i in rng.permutation(len(pool))]
    plan = [(1, ik) for ik in c1_iks] + [(2, ik) for ik in pool[:n_per_class]] + \
           [(3, ik) for ik in pool[n_per_class:2 * n_per_class]]

    by_ik = meta.groupby('ik')['row'].apply(np.asarray)
    picks, h = [], Holdout(queries=pd.DataFrame())
    counters = {1: 0, 2: 0, 3: 0}
    for cls, ik in plan:
        mid = f'h{cls}_{counters[cls]:04d}'
        counters[cls] += 1
        src_rows = np_lib[np_lib['ik'] == ik] if cls == 1 else eligible[eligible['ik'] == ik]
        chosen = _pick(src_rows, rng)
        picks.append(chosen.assign(molecule_id=mid, cls=cls))
        if cls == 1:
            h.exclude_rows[mid] = np_lib.loc[np_lib['ik'] == ik, 'row'].to_numpy(np.int64)
        else:
            h.exclude_rows[mid] = by_ik[ik].astype(np.int64)
        if cls == 3:
            h.exclude_ik14[mid] = {std_ik14(chosen['smiles'].iat[0])}
            h.exclude_ident[mid] = {ik}
    picks = pd.concat(picks, ignore_index=True)

    wanted = set(picks['src'])
    raw = pd.concat([b[b.index.isin(wanted)] for b in iter_spectra(train_path, TEST_COLUMNS + ['ingest_lib'])])
    raw = raw.drop(columns=['ingest_lib'])
    q = picks[['src', 'molecule_id', 'cls', 'smiles']].rename(columns={'smiles': 'truth_smiles'})
    q = q.join(raw, on='src').drop(columns=['src'])
    q.insert(1, 'spectrum_id', [f'{m}_s{i}' for i, m in enumerate(q['molecule_id'])])
    h.queries = q.reset_index(drop=True)
    return h


def evaluate(ranked: dict, holdout: Holdout) -> dict:
    truth = holdout.queries.groupby('molecule_id').agg(cls=('cls', 'first'), smi=('truth_smiles', 'first'))
    out = {}
    for c in (1, 2, 3):
        t = truth[truth['cls'] == c]['smi'].to_dict()
        out[f'mrr_c{c}'] = mrr_at_k(ranked, t) if t else 0.0
    out['mrr_mean'] = float(np.mean([out['mrr_c1'], out['mrr_c2'], out['mrr_c3']]))
    out['n'] = int(len(truth))
    return out
