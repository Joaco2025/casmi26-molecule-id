import gzip
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from casmi.candidates import CandidateIndex
from conftest import CAFFEINE, tiny_train_frame

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_candidates', ROOT / 'scripts' / 'build_candidates.py')
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)


def _gz(path, lines):
    with gzip.open(path, 'wt') as f:
        f.write('\n'.join(lines) + '\n')


@pytest.fixture
def tiny_external(tmp_path):
    ext = tmp_path / 'external'
    ext.mkdir()
    _gz(ext / 'CID-Mass.gz', ['2519\tC8H10N4O2\t194.08037556\t194.08037556',     # caffeine
                              '1\tC9H18NO4+\t204.12358306\t204.12358306',          # charged: dropped
                              '7\tC2H6O\t46.04186\t46.04186',                     # below 150 Da: dropped
                              '99\tC8H10N4O2\t194.08037556\t194.08037556',        # same skeleton, other CID
                              '55\tC10H12O3\t180.0786\t180.0786',                 # non-train compound
                              '66\tC8H10N4O2\t194.08037556\t194.08037556',       # salt SMILES: dropped
                              '3\tC8H10N4O2\t197.09921356\t197.09921356',         # caffeine-d3: dropped
                              '54\tC10H12O3\t180.0786\t180.0786'])                # same ik14 as 55, lower CID
    _gz(ext / 'CID-SMILES.gz', [f'2519\t{CAFFEINE}', '1\tCC[N+](C)(C)C', '7\tCCO',
                                f'99\t{CAFFEINE}', '55\tCOc1ccc(CC(C)=O)cc1O', '66\tCN1C=NC2=C1C(=O)N(C)C(=O)N2C.Cl',
                                '3\t[2H]C([2H])([2H])n1cnc2c1c(=O)n(C)c(=O)n2C', '54\tCOC1=CC(CC(C)=O)=CC=C1O'])
    _gz(ext / 'cid_ik.tsv.gz', ['2519\tRYYVLZVUVIJVGH-UHFFFAOYSA-N', '1\tAAAAAAAAAAAAAA-UHFFFAOYSA-O',
                                '7\tLFQSCWFLJHTTHZ-UHFFFAOYSA-N', '99\tRYYVLZVUVIJVGH-XXXXXXXXSA-N',
                                '55\tBBBBBBBBBBBBBB-UHFFFAOYSA-N', '66\tCCCCCCCCCCCCCC-UHFFFAOYSA-N',
                                '3\tRYYVLZVUVIJVGH-FIBGUPNXSA-N', '54\tBBBBBBBBBBBBBB-UHFFFAOYSA-N'])
    _gz(ext / 'cid_nsid.tsv.gz', ['3\t9000', '2519\t500', '54\t2', '55\t7', '99\t40'])
    _gz(ext / 'CID-PMID.gz', ['2519\t111\t1', '2519\t222\t1', '2519\t222\t2', '99\t333\t1'])
    _gz(ext / 'coconut_lite.csv.gz', [
        'canonical_smiles,standard_inchi_key,molecular_formula',
        f'{CAFFEINE},RYYVLZVUVIJVGH-UHFFFAOYSA-N,C8H10N4O2',
        'OC1=CC=CC=C1C(O)=O,YGSDEFSMJLZEOE-UHFFFAOYSA-N,C7H6O3',            # salicylic acid 138 Da: dropped
        'CC(C)=CCCC(C)=CCOC1OC(CO)C(O)C(O)C1O,QZQJMYCBEOWHRQ-UHFFFAOYSA-N,C16H28O6',
        'CN1C=NC2=C1C(=O)N(C)C(=O)N2C.Cl,ZZZZZZZZZZZZZZ-UHFFFAOYSA-N,C8H11ClN4O2'])
    train = tmp_path / 'train.parquet'
    tiny_train_frame().to_parquet(train)
    return ext, train


def test_build_pool_filters_dedups_and_flags(tiny_external, tmp_path):
    ext, train = tiny_external
    out = tmp_path / 'candidates.parquet'
    bc.build(ext, train, out, memory_limit='1GB', temp_dir=tmp_path / 'tmp', row_group_size=2)
    df = pd.read_parquet(out)
    assert df.ik14.is_unique
    assert set(df.ik14) == {'RYYVLZVUVIJVGH', 'BBBBBBBBBBBBBB', 'QZQJMYCBEOWHRQ',
                            'YAPQBXQYLJRXSA', 'WQZGKKKJIJFFOK'}
    caf = df.set_index('ik14').loc['RYYVLZVUVIJVGH']
    assert caf.n_sid == 500 and caf.n_pmid == 2 and caf.in_coconut and caf.in_train
    assert caf.mono_mass == pytest.approx(194.080376, abs=1e-6)
    assert df.mono_mass.is_monotonic_increasing
    assert not df.smiles.str.contains('[2H]', regex=False).any()
    assert df.set_index('ik14').loc['BBBBBBBBBBBBBB'].smiles == 'COC1=CC(CC(C)=O)=CC=C1O'
    assert len(CandidateIndex(out).query(194.080376, 10)) == 1


def test_build_pool_without_pubchem(tiny_external, tmp_path):
    ext, train = tiny_external
    for f in ['CID-Mass.gz', 'CID-SMILES.gz', 'cid_ik.tsv.gz', 'cid_nsid.tsv.gz', 'CID-PMID.gz']:
        (ext / f).unlink()
    out = tmp_path / 'candidates.parquet'
    bc.build(ext, train, out, memory_limit='1GB', temp_dir=tmp_path / 'tmp', pubchem=False)
    df = pd.read_parquet(out)
    assert set(df.ik14) == {'RYYVLZVUVIJVGH', 'QZQJMYCBEOWHRQ', 'YAPQBXQYLJRXSA', 'WQZGKKKJIJFFOK'}
    assert (df.n_sid == 0).all()
