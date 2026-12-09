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


def test_one_step_products_single_edits_only():
    out = gen.one_step_products(PHENOL)
    smis = [s for s, _, _ in out]
    got = ids(smis)
    for s in ('Oc1ccccc1O', 'COc1ccccc1', 'Cc1ccccc1O', 'c1ccccc1', PHENYL_GLC, 'CC(=O)Oc1ccccc1'):
        assert identity(s) in got
    assert identity(PHENOL) not in got                     # the parent itself is never returned
    assert identity('COc1ccccc1O') not in got              # two edits: not a one-step product
    assert len(smis) == len(set(smis))
    assert {e for _, e, _ in out} <= set(gen.EDITS) | {'deglycosylate'}
    assert all(m is not None and m.GetNumAtoms() > 0 for _, _, m in out)


def test_one_step_products_deglycosylate_and_names():
    out = gen.one_step_products(PHENYL_GLC)
    by_id = {identity(s): e for s, e, _ in out}
    assert by_id.get(identity(PHENOL)) == 'deglycosylate'


def test_one_step_products_cap_interleaves_edits():
    capped = gen.one_step_products(P_CRESOL, max_products=6)
    assert len(capped) == 6
    assert len({e for _, e, _ in capped}) >= 4             # round robin over edit types, not 6 methylations
    assert len(gen.one_step_products(P_CRESOL)) > 6


def test_one_step_products_bad_input():
    assert gen.one_step_products('not a smiles') == []
    assert gen.one_step_products(None) == []
    assert gen.one_step_products('CCO.CCN') == []          # multi-fragment parents are skipped


TIER_DELTAS = {   # formula delta of every tier-only edit (attach; detach = negative)
    'penf': 'C5H8O4', 'glucuronyl': 'C6H8O6', 'malonyl': 'C3H2O3', 'methoxy': 'CH2O', 'glc_c': 'C6H10O5',
    'coumaroyl': 'C9H6O2', 'caffeoyl': 'C9H6O3', 'feruloyl': 'C10H8O3', 'sinapoyl': 'C11H10O4',
    'galloyl': 'C7H4O4', 'benzoyl': 'C7H4O', 'sulfate': 'O3S', 'prenyl_o': 'C5H8', 'prenyl_c': 'C5H8',
    'reduce_co': 'H2'}
TIER_INVERSES = {'deglucuronyl': 'glucuronyl', 'demalonyl': 'malonyl', 'demethoxy': 'methoxy',
                 'decoumaroyl': 'coumaroyl', 'decaffeoyl': 'caffeoyl', 'deferuloyl': 'feruloyl',
                 'desinapoyl': 'sinapoyl', 'degalloyl': 'galloyl', 'debenzoyl': 'benzoyl', 'desulfate': 'sulfate',
                 'deprenyl_o': 'prenyl_o', 'deprenyl_c': 'prenyl_c', 'oxidize_choh': 'reduce_co'}


def _neg(d):
    return tuple((e, -n) for e, n in d)


def test_tier_registry_deltas():
    assert set(gen.TIER_EDITS) == set(TIER_DELTAS) | set(TIER_INVERSES) | {'decarboxyl'}
    for name, f in TIER_DELTAS.items():
        assert gen.TIER_EDITS[name][0] == gen.delta_key(gen.formula_counts(f.replace('O3S', 'O3S1'))), name
    for inv, fwd in TIER_INVERSES.items():
        assert gen.TIER_EDITS[inv][0] == _neg(gen.TIER_EDITS[fwd][0]), inv
    assert gen.TIER_EDITS['decarboxyl'][0] == gen.delta_key({'C': -1, 'O': -2})
    assert not set(gen.TIER_EDITS) & set(gen.EDITS)               # tier-only: never in generate()'s EDITS
    assert gen.TIER_V2_EDITS[:len(gen.ONE_STEP_EDITS)] == gen.ONE_STEP_EDITS


def _by_edit(smiles, edits=None):
    out = {}
    for s, e, _ in gen.one_step_products(smiles, edits=edits or gen.TIER_V2_EDITS):
        out.setdefault(e, set()).add(identity(s))
    return out


def test_tier_attach_edits_on_phenol():
    got = _by_edit(PHENOL)
    want = {'glucuronyl': 'O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O', 'penf': 'OCC1OC(Oc2ccccc2)C(O)C1O',
            'malonyl': 'O=C(O)CC(=O)Oc1ccccc1', 'coumaroyl': 'O=C(C=Cc1ccc(O)cc1)Oc1ccccc1',
            'caffeoyl': 'O=C(C=Cc1ccc(O)c(O)c1)Oc1ccccc1', 'feruloyl': 'COc1cc(C=CC(=O)Oc2ccccc2)ccc1O',
            'sinapoyl': 'COc1cc(C=CC(=O)Oc2ccccc2)cc(OC)c1O', 'galloyl': 'O=C(Oc1ccccc1)c1cc(O)c(O)c(O)c1',
            'benzoyl': 'O=C(Oc1ccccc1)c1ccccc1', 'sulfate': 'O=S(=O)(O)Oc1ccccc1', 'prenyl_o': 'CC(C)=CCOc1ccccc1',
            'prenyl_c': 'CC(C)=CCc1ccccc1O', 'methoxy': 'COc1ccccc1O', 'glc_c': 'OCC1OC(c2ccccc2O)C(O)C(O)C1O'}
    for e, s in want.items():
        assert identity(s) in got.get(e, set()), e


def test_tier_detach_edits():
    cases = [('O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O', 'deglucuronyl', PHENOL),
             ('O=C(O)CC(=O)Oc1ccccc1', 'demalonyl', PHENOL), ('COc1ccccc1O', 'demethoxy', PHENOL),
             ('O=C(C=Cc1ccc(O)cc1)Oc1ccccc1', 'decoumaroyl', PHENOL),
             ('O=C(C=Cc1ccc(O)c(O)c1)Oc1ccccc1', 'decaffeoyl', PHENOL),
             ('COc1cc(C=CC(=O)Oc2ccccc2)ccc1O', 'deferuloyl', PHENOL),
             ('COc1cc(C=CC(=O)Oc2ccccc2)cc(OC)c1O', 'desinapoyl', PHENOL),
             ('O=C(Oc1ccccc1)c1cc(O)c(O)c(O)c1', 'degalloyl', PHENOL), ('O=C(Oc1ccccc1)c1ccccc1', 'debenzoyl', PHENOL),
             ('O=S(=O)(O)Oc1ccccc1', 'desulfate', PHENOL), ('CC(C)=CCOc1ccccc1', 'deprenyl_o', PHENOL),
             ('CC(C)=CCc1ccccc1O', 'deprenyl_c', PHENOL), ('OC(=O)c1ccccc1O', 'decarboxyl', PHENOL),
             ('O=C1CCCCC1', 'reduce_co', 'OC1CCCCC1'), ('OC1CCCCC1', 'oxidize_choh', 'O=C1CCCCC1')]
    for src, e, dst in cases:
        assert identity(dst) in _by_edit(src).get(e, set()), (src, e)


def test_tier_edits_skip_acid_oh_and_keep_formula_deltas():
    acid = _by_edit('O=C(O)c1ccccc1')
    for e in ('malonyl', 'sulfate', 'coumaroyl', 'galloyl', 'benzoyl', 'glucuronyl', 'prenyl_o'):
        assert e not in acid, e                                    # no anhydrides / acyl glycosides on a COOH
    big = 'OCC1OC(Oc2cc(O)c3c(c2)oc(-c2ccc(O)c(O)c2)c(O)c3=O)C(O)C(O)C1O'
    pf = gen.formula_of(big)
    for s, e, _ in gen.one_step_products(big, edits=gen.TIER_V2_EDITS):
        d = gen._sub(gen.formula_of(s), pf)
        want = gen.TIER_EDITS[e][0] if e in gen.TIER_EDITS else (None if e == 'deglycosylate' else gen.EDITS[e][0])
        assert want is None or d == want, (e, s)


def test_one_step_default_is_v1_and_generate_snapshot_unchanged():
    assert [x[:2] for x in gen.one_step_products(P_CRESOL)] == \
        [x[:2] for x in gen.one_step_products(P_CRESOL, edits=gen.ONE_STEP_EDITS)]
    import json
    from pathlib import Path
    snap = json.loads((Path(__file__).parent / 'data' / 'generate_snapshot_2026-11-29.json').read_text())
    for case in snap:
        df = gen.generate(case['parents'], case['targets'])
        rows = [[s, f, int(p), path] for s, f, p, path in df[['smiles', 'formula', 'parent', 'path']]
                .itertuples(index=False)]
        assert rows == case['rows']


def test_charged_or_isotopic_structures_are_skipped_not_fatal():
    # CalcMolFormula gives 'C5H14NO+' / isotopic formulas that formula_counts cannot parse (h2_0038 crash)
    out = gen.generate(['C[N+](C)(C)CCO', '[2H]c1ccccc1O', PHENOL], ['C7H8O', 'C6H15NO'])
    assert identity('COc1ccccc1') in ids(out['smiles'])
