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


def test_time_budget_stops_early():
    big = ['OCC1OC(Oc2cc(O)c3c(c2)oc(-c2ccc(O)c(O)c2)c(O)c3=O)C(O)C(O)C1O'] * 1
    full = gen.generate(big, ['C21H20O12', 'C22H22O12'])
    capped = gen.generate(big, ['C21H20O12', 'C22H22O12'], time_budget=0.0)
    assert len(capped) < len(full)


def test_candidate_rows_features_and_ranking():
    parents = [P_CRESOL, PHENOL]
    bits = np.unpackbits(morgan_packed(['Cc1ccccc1O']).view(np.uint8), bitorder='little').astype(np.float32)
    rows = gen.candidate_rows(parents, parent_rank=[0, 3], parent_kind=[0, 2], targets=['C7H8O'], probs=bits,
                              neigh_smiles=['Cc1ccccc1O'], neigh_mcos=[0.8], exclude_smiles=['COc1ccccc1'],
                              top_n=50)
    cols = {'smiles', 'formula', 'gen_depth', 'gen_parent_tani', 'gen_parent_rank', 'gen_parent_kind', 'enc_cos',
            'enc_tani', 'analog_score', 'nb_tani_max', 'nb_tani_top1', 'gen_score', 'gen_rank'}
    assert cols <= set(rows.columns)
    assert identity('COc1ccccc1') not in ids(rows['smiles'])          # excluded (already in the pool)
    assert identity(rows['smiles'].iat[0]) == identity('Cc1ccccc1O')   # best encoder + analog match first
    assert (rows['gen_rank'].to_numpy() == np.arange(len(rows))).all()
    assert rows['gen_score'].is_monotonic_decreasing
    assert set(rows['gen_depth']) <= {1, 2}
    assert ((rows['gen_parent_tani'] >= 0) & (rows['gen_parent_tani'] <= 1)).all()
    assert set(rows['gen_parent_rank']) <= {0, 3} and set(rows['gen_parent_kind']) <= {0, 2}
    assert len(gen.candidate_rows(parents, [0, 3], [0, 2], ['C7H8O'], None, [], [], top_n=2)) <= 2
    empty = gen.candidate_rows([], [], [], ['C7H8O'], None, [], [])
    assert len(empty) == 0 and cols <= set(empty.columns)


def test_charged_or_isotopic_structures_are_skipped_not_fatal():
    # CalcMolFormula gives 'C5H14NO+' / isotopic formulas that formula_counts cannot parse (h2_0038 crash)
    out = gen.generate(['C[N+](C)(C)CCO', '[2H]c1ccccc1O', PHENOL], ['C7H8O', 'C6H15NO'])
    assert identity('COc1ccccc1') in ids(out['smiles'])
