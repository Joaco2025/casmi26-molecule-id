"""External spectral libraries (msp) -> rows with the train.parquet library columns."""
import numpy as np

from casmi.extlib import iter_msp, normalize_adduct, normalize_record

CAFFEINE = 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C'
MSP = f"""Name: Caffeine
DB#: MSBNK-X-1
SMILES: {CAFFEINE}
Precursor_type: [M+H]+
Spectrum_type: MS2
PrecursorMZ: 195.0877
Instrument_type: LC-ESI-QTOF
Ion_mode: POSITIVE
Num Peaks: 3
110.0713 500
138.0662 999
195.0877 100

NAME: Caffeine again
PRECURSORTYPE: [M+HCOO]-
PRECURSORMZ: 239.0786
IONMODE: Negative
Comments: "SMILES={CAFFEINE}" "author=someone"
Num Peaks: 2
100.5 10; 120.25 20
"""


def test_iter_msp_parses_fields_and_peaks_in_both_dialects():
    recs = list(iter_msp(MSP.splitlines()))
    assert len(recs) == 2
    a, b = recs
    assert a['name'] == 'Caffeine' and a['precursor_type'] == '[M+H]+' and a['precursormz'] == '195.0877'
    assert a['mz'].tolist() == [110.0713, 138.0662, 195.0877] and a['intensity'].tolist() == [500.0, 999.0, 100.0]
    assert b['precursortype'] == '[M+HCOO]-' and b['mz'].tolist() == [100.5, 120.25]


def test_normalize_adduct_variants():
    assert normalize_adduct('[M+H]+') == '[M+H]+'
    assert normalize_adduct('M+H') == '[M+H]+'
    assert normalize_adduct('[M+HCOO]-') == '[M+CH2O2-H]-'
    assert normalize_adduct('[M+FA-H]-') == '[M+CH2O2-H]-'
    assert normalize_adduct('[M+H-H2O]+') == '[M-H2O+H]+'
    assert normalize_adduct('[M-H-H2O]-') == '[M-H2O-H]-'
    assert normalize_adduct('[2M+H]+') is None and normalize_adduct(None) is None


def test_normalize_record_builds_train_like_row():
    a, b = list(iter_msp(MSP.splitlines()))
    row, why = normalize_record(a, 'massbank-test')
    assert why is None
    assert row['normalized_smiles'] == CAFFEINE and row['molecular_formula'] == 'C8H10N4O2'
    assert row['adduct'] == '[M+H]+' and row['ionization_mode'] == 'positive' and row['ingest_lib'] == 'massbank-test'
    assert abs(row['precursor_mz'] - 195.0877) < 1e-9
    assert np.allclose(row['ms2_normalized_intensities'], [500 / 999, 1.0, 100 / 999])
    row, why = normalize_record(b, 'mona-test')     # SMILES from the comments, formate adduct, mode from the field
    assert why is None and row['adduct'] == '[M+CH2O2-H]-' and row['ionization_mode'] == 'negative'


def test_normalize_record_rejections():
    a, _ = list(iter_msp(MSP.splitlines()))

    def why(**kw):
        return normalize_record({**a, **kw}, 'x')[1]

    assert why(smiles='not a smiles') == 'smiles'
    assert why(precursor_type='[2M+H]+') == 'adduct'
    assert why(spectrum_type='MS1') == 'ms_level'
    assert why(instrument_type='GC-EI-TOF') == 'ei'
    assert why(precursormz='250.0') == 'precursor_mismatch'
    assert why(comments='from NIST 20 library') == 'nist'
    assert why(comments='GNPS-NIST14-MATCHES record') is None        # the one explicit exception
    assert why(mz=np.array([]), intensity=np.array([])) == 'no_peaks'
    assert why(smiles='C[N+](C)(C)C') == 'charged'
    no_prec = {k: v for k, v in a.items() if k != 'precursormz'}
    row, w = normalize_record(no_prec, 'x')                            # missing precursor: theoretical value
    assert w is None and abs(row['precursor_mz'] - (194.080376 + 1.007276)) < 1e-4


MGF = f"""BEGIN IONS
PEPMASS=195.0877
CHARGE=0
MSLEVEL=2
SOURCE_INSTRUMENT=LC-ESI-qTof
IONMODE=Positive
ORGANISM=GNPS-LIBRARY
NAME=Caffeine M+H
SMILES={CAFFEINE}
SPECTRUMID=CCMSLIB0001
110.0713\t500.0
138.0662\t999.0
END IONS

BEGIN IONS
PEPMASS=193.0731
MSLEVEL=2
IONMODE=Negative
ORGANISM=GNPS-NIST14-MATCHES
NAME=Caffeine M-H
SMILES={CAFFEINE}
100.5\t10
END IONS

BEGIN IONS
PEPMASS=195.0877
MSLEVEL=2
IONMODE=Positive
ORGANISM=NIST20-SOMETHING
NAME=Caffeine [M+H]+
SMILES={CAFFEINE}
110.0\t1
END IONS
"""


def test_iter_mgf_maps_gnps_fields_to_msp_names():
    from casmi.extlib import iter_mgf
    a, b, c = list(iter_mgf(MGF.splitlines()))
    assert a['library'] == 'GNPS-LIBRARY' and a['instrument_type'] == 'LC-ESI-qTof' and a['pepmass'] == '195.0877'
    assert a['precursor_type'] == '[M+H]+' and a['mz'].tolist() == [110.0713, 138.0662]
    assert b['precursor_type'] == '[M-H]-'          # the sign comes from IONMODE, not from the name
    assert c['precursor_type'] == '[M+H]+'          # bracketed adduct in the name is kept


def test_mgf_records_normalize_and_nist_rule():
    from casmi.extlib import iter_mgf
    a, b, c = list(iter_mgf(MGF.splitlines()))
    row, why = normalize_record(a, 'gnps')
    assert why is None and row['adduct'] == '[M+H]+' and row['ionization_mode'] == 'positive'
    assert normalize_record(b, 'gnps')[1] is None and normalize_record(b, 'gnps')[0]['adduct'] == '[M-H]-'
    assert normalize_record(c, 'gnps')[1] == 'nist'
