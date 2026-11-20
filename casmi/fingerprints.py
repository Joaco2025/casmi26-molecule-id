"""Packed Morgan fingerprints (radius 2, 2048 bits -> 32 uint64 words) and vectorized Tanimoto."""
import numpy as np
from rdkit import RDLogger
from rdkit.Chem import MolFromSmiles, rdFingerprintGenerator

N_BITS = 2048
N_WORDS = 32
_BLOCK = 4096
_GEN = None


def _generator():
    # Generator objects are not picklable: create lazily at module level.
    global _GEN
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    return _GEN


def morgan_packed(smiles_list):
    """(n, 32) uint64; invalid SMILES -> zero row."""
    gen = _generator()
    bits = np.zeros((len(smiles_list), N_BITS), dtype=np.uint8)
    RDLogger.DisableLog('rdApp.*')   # global, like casmi/metric.py; never re-enabled (invalid SMILES are expected)
    for i, smi in enumerate(smiles_list):
        mol = MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            bits[i] = gen.GetFingerprintAsNumPy(mol)
    return np.packbits(bits, axis=1, bitorder='little').view(np.uint64)


def _tanimoto(inter, union):
    out = np.zeros(inter.shape, dtype=np.float32)
    np.divide(inter, union, out=out, where=union > 0)
    return out


def tanimoto_one_to_many(q, db):
    """q (32,), db (n,32) -> (n,) float32; empty union -> 0."""
    inter = np.bitwise_count(db & q).sum(-1, dtype=np.int64)
    union = np.bitwise_count(db | q).sum(-1, dtype=np.int64)
    return _tanimoto(inter, union)


def tanimoto_matrix(a, b):
    """a (m,32), b (n,32) -> (m,n) float32, processed in blocks of 4096 rows of b."""
    out = np.empty((len(a), len(b)), dtype=np.float32)
    for s in range(0, len(b), _BLOCK):
        blk = b[s:s + _BLOCK]
        inter = np.bitwise_count(a[:, None, :] & blk[None, :, :]).sum(-1, dtype=np.int64)
        union = np.bitwise_count(a[:, None, :] | blk[None, :, :]).sum(-1, dtype=np.int64)
        out[:, s:s + _BLOCK] = _tanimoto(inter, union)
    return out
