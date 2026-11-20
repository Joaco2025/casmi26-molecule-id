import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator, MolFromSmiles
from casmi.fingerprints import morgan_packed, tanimoto_one_to_many, tanimoto_matrix
from conftest import CAFFEINE, THEOBROMINE, GLUCOSE


def test_tanimoto_matches_rdkit():
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref = DataStructs.TanimotoSimilarity(gen.GetFingerprint(MolFromSmiles(CAFFEINE)),
                                         gen.GetFingerprint(MolFromSmiles(THEOBROMINE)))
    fp = morgan_packed([CAFFEINE, THEOBROMINE])
    assert fp.shape == (2, 32) and fp.dtype == np.uint64
    assert abs(tanimoto_one_to_many(fp[0], fp[1:])[0] - ref) < 1e-6


def test_invalid_smiles_gives_zero_row_and_zero_similarity():
    fp = morgan_packed(['C1CC(', CAFFEINE])
    assert not fp[0].any()
    assert tanimoto_one_to_many(fp[0], fp).tolist() == [0.0, 0.0]


def test_matrix_agrees_with_one_to_many():
    fp = morgan_packed([CAFFEINE, THEOBROMINE, GLUCOSE])
    m = tanimoto_matrix(fp, fp)
    assert np.allclose(np.diag(m), 1.0) and np.allclose(m[1], tanimoto_one_to_many(fp[1], fp))
    assert m.dtype == np.float32


def test_morgan_packed_does_not_reenable_rdkit_logging():
    import re
    from rdkit import rdBase
    import casmi.metric  # noqa: F401  (disables rdApp.* globally at import)
    morgan_packed(['C1CC(', CAFFEINE])
    assert re.search(r'rdApp\.error:\s*disabled', rdBase.LogStatus())
