import numpy as np
import pandas as pd

from casmi.fingerprints import morgan_packed
from casmi.metric import identity

from casmi import gen_rank  # noqa: E402

CRESOLS = ['Cc1ccc(O)cc1', 'Cc1cccc(O)c1', 'COc1ccccc1', 'OCc1ccccc1']   # C7H8O pool rows


def head_frame(smiles=CRESOLS, enc=(0.1, 0.4, 0.3, 0.2)):
    n = len(smiles)
    df = pd.DataFrame({'smiles': smiles, 'in_pool': 1.0, 'enc_tani': list(enc), 'enc_cos': list(enc),
                       'n_same_formula': 4.0, 'nb_n': 1.0, 'nb_mcos_max': 0.8, 'nb_mcos_mean': 0.8,
                       'n_pool': float(n), 'is_pos': 1.0, 'n_spectra': 1.0, 'adduct_code': 0.0,
                       'lib_cos': 0.0, 'lib_matched': 0.0, 'analog_score': 0.1, 'nb_tani_max': 0.2,
                       'nb_tani_top1': 0.2, 'pop': 1.0, 'log_nsid': 1.0, 'log_npmid': 0.0, 'in_coconut': 0.0,
                       'mass_err_ppm': 0.0, 'frac_same_formula': 1.0, 'rule_score': 1.0,
                       'rule_rank': np.arange(n, dtype=float)})
    df.attrs['fps'] = morgan_packed(smiles)
    return df


def group():
    return pd.DataFrame({'precursor_mz': [109.0648], 'adduct': ['[M+H]+'], 'ionization_mode': ['positive']})


def test_select_parents_rule_then_enc_and_skip():
    s, r, k = gen_rank.select_parents(CRESOLS, np.array([0.1, 0.4, 0.3, 0.9]), np.array([False, True, False, False]),
                                      n_rule=2, n_enc=1)
    assert s == [CRESOLS[0], CRESOLS[2], CRESOLS[3]]     # skipped row 1 never a parent; enc pick = row 3
    assert r == [0.0, 2.0, 3.0] and k == [0, 0, 1]


def test_generated_rows_layout():
    neigh = pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]})   # a parent is never returned: not the target
    out = gen_rank.generated_rows(group(), head_frame(), neigh, None, k=500, time_budget=None, top_n=50)
    assert len(out) > 0
    assert identity('Cc1ccccc1O') in {identity(s) for s in out['smiles']}
    assert not set(map(identity, CRESOLS)) & set(map(identity, out['smiles']))     # pool rows never regenerated
    assert (out['is_generated'] == 1).all() and (out['in_pool'] == 0).all() and (out['lib_cos'] == 0).all()
    for c in gen_rank.POOL_ONLY_NAN:
        assert out[c].isna().all()
    assert (out['rule_rank'] == 500 + out['gen_rank']).all()
    assert (out['nb_n'] == 1.0).all() and (out['n_same_formula'] == 4.0).all()
    assert out['mass_err_ppm'].abs().max() < 20


class FakeLTR:
    k = 500
    features = ['enc_tani', 'is_generated']

    def predict(self, frame):
        return frame['enc_tani'].to_numpy() + 0.0 * frame['is_generated'].fillna(0).to_numpy()


def test_ltr_gen_order_can_put_a_generated_candidate_first():
    target = 'Cc1ccccc1O'   # not in the pool; the encoder points at it
    bits = np.unpackbits(morgan_packed([target]).view(np.uint8), bitorder='little').astype(np.float32)
    neigh = pd.DataFrame({'smiles': ['Cc1ccccc1'], 'mcos': [0.8]})   # a parent is never returned: not the target
    out = gen_rank.ltr_gen_order([], head_frame(), neigh, group(), FakeLTR(), bits, time_budget=None)
    assert identity(out[0]) == identity(target)
    assert len(out) == len({identity(s) for s in out}) <= 25


def test_ltr_gen_order_drops_excluded_pool_rows_but_keeps_generated_truth():
    target = 'Cc1ccccc1O'
    bits = np.unpackbits(morgan_packed([target]).view(np.uint8), bitorder='little').astype(np.float32)
    head = head_frame(CRESOLS + ['Oc1ccccc1C'], enc=(0.1, 0.4, 0.3, 0.2, 0.0))   # last row = the truth, in the pool
    neigh = pd.DataFrame({'smiles': ['Cc1ccc(O)cc1'], 'mcos': [0.8]})
    out = gen_rank.ltr_gen_order([], head, neigh, group(), FakeLTR(), bits, exclude_ident={identity(target)},
                                 time_budget=None)
    assert identity(target) not in {identity(s) for s in out}   # excluded pool row gone, and not regenerated:
    # the truth's pool smiles is in exclude_smiles, exactly as in build_ltr_dataset_gen (K rows incl. excluded)
