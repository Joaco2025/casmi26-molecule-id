import numpy as np
import pytest

from casmi.fingerprints import morgan_packed
from casmi.metric import identity

from casmi import generate as gen  # noqa: E402

PHENOL = 'Oc1ccccc1'
P_CRESOL = 'Cc1ccc(O)cc1'
PHENYL_GLC = 'OCC1OC(Oc2ccccc2)C(O)C(O)C1O'


def ids(smiles):
    return {identity(s) for s in smiles}


def test_formula_of_and_delta():
    assert gen.formula_of(PHENOL) == {'C': 6, 'H': 6, 'O': 1}
    assert gen.formula_delta('C7H8O', 'C6H6O') == gen.delta_key({'C': 1, 'H': 2})


def test_methyl_move_reaches_positional_isomer():
    out = gen.generate([P_CRESOL], ['C7H8O'])
    got = ids(out['smiles'])
    assert identity('Cc1ccccc1O') in got
    assert identity(P_CRESOL) not in got             # the parent itself is never returned
    assert identity('COc1ccccc1') in got             # demethylate C + methylate O


def test_single_edits_hydroxylate_and_o_methylate():
    assert identity('Oc1ccccc1O') in ids(gen.generate([PHENOL], ['C6H6O2'])['smiles'])
    assert identity('COc1ccccc1') in ids(gen.generate([PHENOL], ['C7H8O'])['smiles'])


def test_depth_two_methoxylation():
    assert identity('COc1ccccc1O') in ids(gen.generate([PHENOL], ['C7H8O2'])['smiles'])
    assert identity('COc1ccccc1O') not in ids(gen.generate([PHENOL], ['C7H8O2'], max_depth=1)['smiles'])


def test_glycoside_detach_and_attach():
    assert identity(PHENOL) in ids(gen.generate([PHENYL_GLC], ['C6H6O'])['smiles'])
    assert identity(PHENYL_GLC) in ids(gen.generate([PHENOL], ['C12H16O6'])['smiles'])


def test_outputs_match_target_formula_and_are_unique():
    out = gen.generate([P_CRESOL, PHENOL], ['C7H8O', 'C7H8O2'])
    assert len(out) > 0
    assert set(out['formula']) <= {'C7H8O', 'C7H8O2'}
    assert out['smiles'].is_unique
    assert {'smiles', 'formula', 'parent', 'path'} <= set(out.columns)


def test_aromatic_nh_methylation_is_valid():
    out = gen.generate(['c1ccc2[nH]ccc2c1'], ['C9H9N'])
    assert identity('Cn1ccc2ccccc21') in ids(out['smiles'])


def test_bad_inputs_are_skipped():
    out = gen.generate(['not a smiles', PHENOL], ['C7H8O', 'garbage'])
    assert identity('COc1ccccc1') in ids(out['smiles'])
    assert len(gen.generate([], ['C7H8O'])) == 0


def test_max_products_caps_output():
    out = gen.generate([P_CRESOL], ['C7H8O', 'C8H10O', 'C7H8O2'], max_products=3)
    assert len(out) <= 3


def test_score_candidates_prefers_encoder_match():
    cands = ['Cc1ccccc1O', 'COc1ccccc1', 'Cc1ccc(O)cc1']
    bits = np.unpackbits(morgan_packed([cands[1]]).view(np.uint8), bitorder='little').astype(np.float32)
    s = gen.score_candidates(cands, enc_probs=bits)
    assert int(np.argmax(s['enc_tani'].to_numpy())) == 1
    s2 = gen.score_candidates(cands, enc_probs=None, neigh_smiles=[cands[2]], neigh_mcos=[0.9])
    assert int(np.argmax(s2['analog_score'].to_numpy())) == 2
    assert (s2['enc_tani'] == 0).all()


def test_merge_tail_keeps_head_and_fills_slots():
    base = ['C' * i for i in range(1, 26)]             # 25 distinct alkanes
    novel = ['Oc1ccccc1', 'CCO', 'Cc1ccccc1O']        # CCO duplicates nothing in base (base has no O)
    out = gen.merge_tail(base, novel, n_slots=2)
    assert len(out) == 25
    assert out[:23] == base[:23]
    assert out[23:] == ['Oc1ccccc1', 'CCO']
    short = gen.merge_tail(base[:3], novel, n_slots=2)
    assert short == base[:3] + novel                 # free slots are filled by generated candidates
    dup = gen.merge_tail(base, ['CCC', 'CCO'], n_slots=2)   # CCC (propane) is already in base
    assert dup[23:] == ['CCO', base[23]]
