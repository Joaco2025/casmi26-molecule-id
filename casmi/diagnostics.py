"""Pool and analog diagnostics (E1-E4) for the local harness."""
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.fingerprints import morgan_packed, tanimoto_one_to_many
from casmi.metric import identity
from casmi.ranker import MAX_OUT, _pool, analog_neighbours, molecule_mass


def _formula(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return CalcMolFormula(mol) if mol is not None else None


def _truth_rows(group, idx, truth_smiles, exclude_ik14=None):
    """(pool, same-formula rows, same-formula rows whose metric identity is the truth's)."""
    pool = _pool(idx, molecule_mass(group), exclude_ik14)
    formula = _formula(truth_smiles)
    same = pool[pool['formula'] == formula] if formula is not None else pool.iloc[:0]
    key = identity(truth_smiles)
    hit = np.array([key is not None and identity(s) == key for s in same['smiles']], dtype=bool)
    return pool, same, same[hit]


def pool_stats(group, idx, truth_smiles, exclude_ik14=None) -> dict:
    """Size of the mass-matched pool, how many rows share the truth formula, and the random-order MRR ceiling."""
    pool, same, match = _truth_rows(group, idx, truth_smiles, exclude_ik14)
    n, in_pool = len(same), len(match) > 0
    random_mrr = sum(1.0 / r for r in range(1, min(n, MAX_OUT) + 1)) / n if in_pool else 0.0
    return {'n_pool': int(len(pool)), 'n_same_formula': int(n), 'truth_in_pool': bool(in_pool),
            'random_mrr': float(random_mrr)}


def truth_in_coconut(group, idx, truth_smiles, exclude_ik14=None) -> bool:
    """E4: the truth is in the pool and its pool row is flagged in_coconut."""
    return bool(_truth_rows(group, idx, truth_smiles, exclude_ik14)[2]['in_coconut'].any())


def analog_oracle(group, analogs, lib, truth_smiles, exclude_lib_ik) -> dict:
    """Best Morgan Tanimoto between the truth and any spectral analog found for the molecule (E3)."""
    neigh = analog_neighbours(group, analogs, lib, exclude_lib_ik)
    if not len(neigh):
        return {'max_tanimoto': 0.0, 'n_neighbours': 0}
    q = morgan_packed([truth_smiles])[0]
    sim = tanimoto_one_to_many(q, morgan_packed(neigh['smiles'].tolist()))
    return {'max_tanimoto': float(np.max(sim)), 'n_neighbours': int(len(neigh))}


def permute_in_blocks(keys, block: int = 10, seed: int = 0) -> dict:
    """Derangement within consecutive blocks (keys pre-sorted, e.g. by precursor mass): no key maps to itself.

    Each block is cyclically shifted by a random 1..len-1; a remainder block of size 1 joins the previous block."""
    keys = list(keys)
    rng = np.random.default_rng(seed)
    starts = list(range(0, len(keys), block))
    if len(starts) > 1 and len(keys) - starts[-1] == 1:
        starts.pop()
    out = {}
    for i, s in enumerate(starts):
        blk = keys[s:starts[i + 1] if i + 1 < len(starts) else len(keys)]
        shift = int(rng.integers(1, len(blk))) if len(blk) > 1 else 0
        out.update({k: blk[(j + shift) % len(blk)] for j, k in enumerate(blk)})
    return out


def truth_rank(ranked, truth_smiles):
    """1-based position of the truth (metric identity) in a ranked SMILES list, None when absent."""
    key = identity(truth_smiles)
    for pos, smi in enumerate(ranked, 1):
        if key is not None and identity(smi) == key:
            return pos
    return None
