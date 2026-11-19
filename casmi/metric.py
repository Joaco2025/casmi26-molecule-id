"""Identity keys and MRR@k, ported from the official metric (metric/casmi-mean-reciprocal-rank)."""
from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=1_000_000)
def _identity(smiles: str):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Stereo is stripped before tautomer canonicalization, exactly as the official metric does.
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_tautomer_canonicalizer.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def identity(smiles):
    if not isinstance(smiles, str):
        return None
    return _identity(smiles)


def std_ik14(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(mol)[:14] if mol is not None else None
    except (ValueError, RuntimeError, TypeError):
        return None


def mrr_at_k(ranked: dict, truth: dict, k: int = 25) -> float:
    if not truth:
        return 0.0
    total = 0.0
    for mid, answer in truth.items():
        key = identity(answer)
        for pos, smi in enumerate(ranked.get(mid, [])[:k], 1):
            if key is not None and identity(smi) == key:
                total += 1.0 / pos
                break
    return total / len(truth)
