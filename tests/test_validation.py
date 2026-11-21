import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.data import LIBRARY_COLUMNS, iter_spectra
from casmi.fingerprints import morgan_packed
from casmi.library import SpectralLibrary
from casmi.metric import identity
from casmi.fingerprints import tanimoto_one_to_many
from casmi.validation import (Holdout, build_holdout, evaluate, honest_variant, paired_bootstrap,
                              paired_bootstrap_by_class, reciprocal_ranks)
from conftest import _row

ALCOHOLS = ['C' * n + 'O' for n in range(10, 40)]
TINY_NP = {identity(s) for s in ALCOHOLS[5:]}
ENVEDA_ONLY = ['C' * n + 'O' for n in range(40, 45)]


@pytest.fixture
def val_train(tmp_path):
    rows = []
    for i, smi in enumerate(ALCOHOLS):
        formula = CalcMolFormula(Chem.MolFromSmiles(smi))
        mz = 14.01565 * (i + 10) + 18.010565 + 1.007276
        libs = (['enveda-np-examples'] if i < 5 else []) + ['gnps', 'massbank', 'mona']
        for j, lib in enumerate(libs):
            adduct = '[M+H]+' if j % 2 == 0 else '[M+Na]+'
            prec = mz if adduct == '[M+H]+' else mz - 1.007276 + 22.989221
            rows.append(_row(smi, formula, f'IK{i:012d}', adduct, 'positive', prec,
                             [41.04 + j, 55.05, 69.07, 83.08], [0.5, 1.0, 0.7, 0.3], lib))
    for k, smi in enumerate(ENVEDA_ONLY):  # appended last: enveda-180-only structures (class 2b candidates)
        formula = CalcMolFormula(Chem.MolFromSmiles(smi))
        mz = 14.01565 * (k + 40) + 18.010565 + 1.007276
        rows.append(_row(smi, formula, f'IK{k + 100:012d}', '[M+H]+', 'positive', mz,
                         [41.04, 55.05, 69.07, 83.08], [0.5, 1.0, 0.7, 0.3], 'enveda-180'))
    path = tmp_path / 'val_train.parquet'
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


@pytest.fixture
def val_meta(val_train):
    return SpectralLibrary.build(iter_spectra(val_train, LIBRARY_COLUMNS), workers=1).meta


def test_holdout_disjoint_and_sized(val_meta, val_train):
    h = build_holdout(val_meta, val_train, np_iks=TINY_NP, n_per_class=5, seed=0)
    g = h.queries.groupby('cls').molecule_id.nunique()
    assert g[1] == 5 and g[2] == 5 and g[3] == 5
    by_cls = h.queries.groupby('cls').truth_smiles.apply(set)
    assert not (by_cls[2] & by_cls[3]) and not (by_cls[1] & by_cls[2])
    assert h.queries.groupby('molecule_id').size().max() <= 3


def test_class1_queries_come_from_np_examples(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    assert set(h.queries[h.queries.cls == 1].instrument_type) == {'timsTOF'}
    assert h.queries.spectrum_id.is_unique


def test_class2_hides_all_rows_class1_keeps_others(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    m2 = h.queries[h.queries.cls == 2].molecule_id.iloc[0]
    ik = identity(h.queries[h.queries.molecule_id == m2].truth_smiles.iloc[0])
    assert set(h.exclude_rows[m2]) == set(val_meta.row[val_meta.ik == ik])
    m1 = h.queries[h.queries.cls == 1].molecule_id.iloc[0]
    assert set(h.exclude_rows[m1]) <= set(val_meta.row[val_meta.ingest_lib == 'enveda-np-examples'])
    assert m1 not in h.exclude_ik14 and m2 not in h.exclude_ik14


def test_class3_hides_truth_from_pool(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    m3 = h.queries[h.queries.cls == 3].molecule_id.iloc[0]
    truth = h.queries[h.queries.molecule_id == m3].truth_smiles.iloc[0]
    assert h.exclude_ident[m3] == {identity(truth)} and len(h.exclude_ik14[m3]) == 1


def test_deterministic(val_meta, val_train):
    a = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    b = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    assert a.queries.drop(columns=['ms2_mzs', 'ms2_normalized_intensities']).equals(
        b.queries.drop(columns=['ms2_mzs', 'ms2_normalized_intensities']))


def test_save_load_roundtrip(val_meta, val_train, tmp_path):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    h.save(tmp_path / 'h')
    h2 = Holdout.load(tmp_path / 'h')
    assert h2.queries.molecule_id.tolist() == h.queries.molecule_id.tolist()
    assert {k: set(v) for k, v in h2.exclude_rows.items()} == {k: set(v) for k, v in h.exclude_rows.items()}
    assert h2.exclude_ident == h.exclude_ident


def test_evaluate_per_class(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    perfect = {m: [s] for m, s in h.queries.groupby('molecule_id').truth_smiles.first().items()}
    r = evaluate(perfect, h)
    assert r['mrr_c1'] == r['mrr_c2'] == r['mrr_c3'] == r['mrr_mean'] == 1.0 and r['n'] == 15
    assert evaluate({}, h)['mrr_mean'] == 0.0


def _same_queries(a, b):
    drop = ['ms2_mzs', 'ms2_normalized_intensities']
    return a.queries.drop(columns=drop).equals(b.queries.drop(columns=drop))


def test_v1_holdout_unchanged_by_new_defaults(val_meta, val_train):
    a = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    b = build_holdout(val_meta, val_train, TINY_NP, 5, 0, n_c2b=0)
    assert _same_queries(a, b)
    assert {k: set(v) for k, v in a.exclude_rows.items()} == {k: set(v) for k, v in b.exclude_rows.items()}
    assert a.exclude_ik14 == b.exclude_ik14 and a.exclude_ident == b.exclude_ident
    assert set(a.queries.cls) == {1, 2, 3}
    assert all(not v for k, v in a.exclude_lib_ik.items() if k.startswith('h1_'))


def test_class2b_does_not_change_v1_picks(val_meta, val_train):
    a = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    b = build_holdout(val_meta, val_train, TINY_NP, 5, 0, n_c2b=3)
    drop = ['ms2_mzs', 'ms2_normalized_intensities']
    assert a.queries.drop(columns=drop).equals(b.queries[b.queries.cls != 4].reset_index(drop=True).drop(columns=drop))


def test_class2b_is_enveda180_only_and_hidden(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0, n_c2b=3)
    q = h.queries[h.queries.cls == 4]
    assert q.molecule_id.nunique() == 3 and set(q.molecule_id) == {'h4_0000', 'h4_0001', 'h4_0002'}
    truths = {identity(s) for s in q.truth_smiles}
    assert not truths & {identity(s) for s in h.queries[h.queries.cls != 4].truth_smiles}
    for mid, g in q.groupby('molecule_id'):
        ik = identity(g.truth_smiles.iat[0])
        assert set(val_meta.ingest_lib[val_meta.ik == ik]) == {'enveda-180'}
        assert set(h.exclude_rows[mid]) == set(val_meta.row[val_meta.ik == ik])
        assert h.exclude_lib_ik[mid] == {ik} and mid not in h.exclude_ik14 and mid not in h.exclude_ident


def test_class2b_requires_all_rows_enveda180(val_meta, val_train):
    # only the 5 enveda-180-only alcohols qualify; asking for more yields at most 5
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0, n_c2b=50)
    assert h.queries[h.queries.cls == 4].molecule_id.nunique() == 5


def test_class3_neighbours_are_hidden_from_library(val_meta, val_train):
    iks = val_meta.drop_duplicates('ik')
    fps = (iks.ik.to_numpy(), morgan_packed(iks.smiles.tolist()))
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0, lib_fps=fps, c3_neighbour_tanimoto=0.7)
    mid = h.queries[h.queries.cls == 3].molecule_id.iat[0]
    ik = identity(h.queries[h.queries.molecule_id == mid].truth_smiles.iat[0])
    assert ik in h.exclude_lib_ik[mid] and len(h.exclude_lib_ik[mid]) > 1
    assert set(val_meta.row[val_meta.ik.isin(h.exclude_lib_ik[mid])]) <= set(h.exclude_rows[mid])
    assert h.exclude_ident[mid] == {ik}  # pool exclusions stay truth-only
    m2 = h.queries[h.queries.cls == 2].molecule_id.iat[0]
    assert len(h.exclude_lib_ik[m2]) == 1


def test_c3_neighbours_without_fps_raises(val_meta, val_train):
    with pytest.raises(ValueError):
        build_holdout(val_meta, val_train, TINY_NP, 5, 0, c3_neighbour_tanimoto=0.7)


def test_load_v1_exclusions_without_lib_ik(tmp_path, val_meta, val_train):
    import json
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    h.save(tmp_path / 'h')
    assert Holdout.load(tmp_path / 'h').exclude_lib_ik == h.exclude_lib_ik
    f = tmp_path / 'h' / 'exclusions.json'
    ex = json.loads(f.read_text())
    ex.pop('lib_ik')
    f.write_text(json.dumps(ex))
    assert Holdout.load(tmp_path / 'h').exclude_lib_ik == {}


def test_class1_has_explicit_empty_lib_ik_and_plain_str(val_meta, val_train):
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0)
    c1 = [m for m in h.queries[h.queries.cls == 1].molecule_id.unique()]
    assert c1 and all(h.exclude_lib_ik[m] == set() for m in c1)
    iks = val_meta.drop_duplicates('ik')
    fps = (iks.ik.to_numpy(), morgan_packed(iks.smiles.tolist()))
    h = build_holdout(val_meta, val_train, TINY_NP, 5, 0, n_c2b=2, lib_fps=fps, c3_neighbour_tanimoto=0.7)
    assert all(type(x) is str for v in h.exclude_lib_ik.values() for x in v)


def _synthetic_holdout():
    smiles = {1: 'CCO', 2: 'CCCO', 3: 'CCCCO', 4: 'CCCCCO'}
    q = pd.DataFrame({'molecule_id': [f'm{c}' for c in smiles], 'cls': list(smiles),
                      'truth_smiles': list(smiles.values())})
    return Holdout(queries=q), smiles


def test_reciprocal_ranks_zero_when_absent():
    rr = reciprocal_ranks({'a': ['CCCC', 'CCO'], 'b': ['CCCC']}, {'a': 'CCO', 'b': 'CCO', 'c': 'CCO'})
    assert rr == {'a': 0.5, 'b': 0.0, 'c': 0.0}


def test_evaluate_reports_c2b_recall_and_lb_estimate():
    h, s = _synthetic_holdout()
    ranked = {'m1': [s[1]], 'm4': ['CCCC', s[4]], 'm2': ['CCCCCCCCCC'], 'm3': []}
    r = evaluate(ranked, h)
    assert r['mrr_c1'] == 1.0 and r['mrr_c2b'] == 0.5 and r['mrr_c2'] == r['mrr_c3'] == 0.0
    assert r['recall25_c1'] == 1.0 and r['recall25_c2b'] == 1.0
    assert r['recall25_c2'] == 0.0 and r['recall25_c3'] == 0.0
    assert r['mrr_mean_b'] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert r['mrr_lb_est'] == pytest.approx(0.16 * 1.0 + 0.45 * 0.5)
    assert r['rr'] == {'m1': 1.0, 'm2': 0.0, 'm3': 0.0, 'm4': 0.5} and r['n'] == 4


def test_evaluate_without_c2b_molecules_gives_zero():
    h, s = _synthetic_holdout()
    h.queries = h.queries[h.queries.cls != 4]
    r = evaluate({}, h)
    assert r['mrr_c2b'] == 0.0 and r['recall25_c2b'] == 0.0


def test_paired_bootstrap_detects_uniform_gain():
    a = {f'm{i}': 0.0 for i in range(50)}
    b = {k: 1.0 for k in a}
    out = paired_bootstrap(a, b)
    assert out['diff'] == 1.0 and out['lo'] == out['hi'] == 1.0


def test_paired_bootstrap_zero_when_identical():
    a = {f'm{i}': i / 50 for i in range(50)}
    assert paired_bootstrap(a, dict(a))['diff'] == 0.0


def test_paired_bootstrap_negative_diff_when_b_worse():
    a = {f'm{i}': 1.0 for i in range(50)}
    b = {k: 0.0 for k in a}
    out = paired_bootstrap(a, b)
    assert out['diff'] == -1.0 and out['lo'] == out['hi'] == -1.0


def test_paired_bootstrap_by_class_filters_molecules():
    from casmi.validation import paired_bootstrap_by_class
    a = {f'0:m{i}': 0.0 for i in range(40)}
    b = {k: (1.0 if int(k.split('m')[1]) < 20 else 0.5) for k in a}
    classes = {k: ('c1' if int(k.split('m')[1]) < 20 else 'c2b') for k in a}
    out = paired_bootstrap_by_class(a, b, classes)
    assert set(out) == {'c1', 'c2b'}
    assert out['c1']['diff'] == 1.0 and out['c1']['lo'] == out['c1']['hi'] == 1.0
    assert out['c2b']['diff'] == 0.5 and out['c2b']['lo'] == out['c2b']['hi'] == 0.5
    assert out['c2b']['n'] == 20 and out['c1']['n'] == 20


def test_paired_bootstrap_by_class_ignores_unclassified_molecules():
    from casmi.validation import paired_bootstrap_by_class
    out = paired_bootstrap_by_class({'x': 0.0, 'y': 0.0}, {'x': 1.0, 'y': 1.0}, {'x': 'c3'})
    assert set(out) == {'c3'} and out['c3']['n'] == 1


CAFFEINE = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'
ISOCAFFEINE = 'Cn1c(=O)c2c(ncn2C)n(C)c1=O'
GLUCOSE = 'OCC1OC(O)C(O)C(O)C1O'


def _honest_fixture(cls=2):
    iks = np.array(['IKCAF', 'IKISO', 'IKGLU'])
    fps = morgan_packed([CAFFEINE, ISOCAFFEINE, GLUCOSE])
    lib_meta = pd.DataFrame({'row': np.arange(6), 'ik': ['IKCAF', 'IKISO', 'IKISO', 'IKGLU', 'IKGLU', 'IKCAF']})
    q = pd.DataFrame({'molecule_id': ['m1', 'm1', 'c1'], 'spectrum_id': ['m1_s0', 'm1_s1', 'c1_s0'],
                      'cls': [cls, cls, 1], 'truth_smiles': [CAFFEINE, CAFFEINE, GLUCOSE]})
    h = Holdout(queries=q, exclude_rows={'m1': np.array([0, 5]), 'c1': np.array([3])},
                exclude_ik14={'m1': {'X'} if cls == 3 else set()}, exclude_ident={'m1': {'IKCAF'} if cls == 3 else set()},
                exclude_lib_ik={'m1': {'IKCAF'}, 'c1': set()})
    return h, iks, fps, lib_meta


def test_honest_variant_hides_near_neighbours():
    h, iks, fps, meta = _honest_fixture()
    assert tanimoto_one_to_many(fps[0], fps)[1] >= 0.5 > tanimoto_one_to_many(fps[0], fps)[2]
    out = honest_variant(h, iks, fps, threshold=0.5, lib_meta=meta)
    assert out.exclude_lib_ik['m1'] == {'IKCAF', 'IKISO'}
    assert set(out.exclude_rows['m1'].tolist()) == {0, 1, 2, 5}
    assert h.exclude_lib_ik['m1'] == {'IKCAF'}   # input untouched


def test_honest_variant_leaves_class1_and_pool_exclusions():
    h, iks, fps, meta = _honest_fixture(cls=3)
    out = honest_variant(h, iks, fps, threshold=0.5, lib_meta=meta)
    assert out.exclude_lib_ik['c1'] == set() and out.exclude_rows['c1'].tolist() == [3]
    assert out.exclude_ik14 == h.exclude_ik14 and out.exclude_ident == h.exclude_ident


def test_honest_variant_is_idempotent():
    h, iks, fps, meta = _honest_fixture()
    once = honest_variant(h, iks, fps, threshold=0.5, lib_meta=meta)
    twice = honest_variant(once, iks, fps, threshold=0.5, lib_meta=meta)
    assert twice.exclude_lib_ik == once.exclude_lib_ik
    assert {k: v.tolist() for k, v in twice.exclude_rows.items()} == {k: v.tolist() for k, v in once.exclude_rows.items()}


def test_cluster_bootstrap_wider_than_iid():
    rng = np.random.default_rng(1)
    base = rng.random(50)
    rr_a = {f'{c}_{j}': 0.0 for c in range(50) for j in range(5)}
    rr_b = {f'{c}_{j}': float(base[c]) for c in range(50) for j in range(5)}
    clusters = {k: k.split('_')[0] for k in rr_a}
    iid = paired_bootstrap(rr_a, rr_b)
    cl = paired_bootstrap(rr_a, rr_b, clusters=clusters)
    assert cl['diff'] == pytest.approx(iid['diff'])
    assert cl['hi'] - cl['lo'] > 1.5 * (iid['hi'] - iid['lo'])
    by = paired_bootstrap_by_class(rr_a, rr_b, {k: 'c2' for k in rr_a}, clusters=clusters)
    assert by['c2']['hi'] - by['c2']['lo'] == pytest.approx(cl['hi'] - cl['lo'])


def test_cluster_bootstrap_none_matches_previous():
    rr_a = {f'm{i}': i / 10 for i in range(10)}
    rr_b = {f'm{i}': (i % 3) / 3 for i in range(10)}
    d = np.array([rr_b[m] - rr_a[m] for m in sorted(rr_a)])
    idx = np.random.default_rng(0).integers(0, len(d), size=(2000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    assert paired_bootstrap(rr_a, rr_b) == {'diff': float(d.mean()), 'lo': float(lo), 'hi': float(hi)}
    assert paired_bootstrap(rr_a, rr_b, clusters=None) == paired_bootstrap(rr_a, rr_b)
