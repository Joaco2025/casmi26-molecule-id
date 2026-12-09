"""External MS/MS libraries in msp format (MassBank, MoNA) -> rows with the library columns of train.parquet.

Only what the rest of the pipeline can use is kept: MS2 spectra of neutral structures with a parsable SMILES, one of
the adducts of casmi.chem.ADDUCT_DELTA, and a precursor consistent with that adduct. Anything that mentions NIST is
dropped (competition rule), except GNPS-NIST14-MATCHES, which the host allows explicitly."""
import re
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ADDUCT_DELTA, formula_mass

RDLogger.DisableLog('rdApp.*')

_ALIASES = {
    '[M+HCOO]-': '[M+CH2O2-H]-', '[M+FA-H]-': '[M+CH2O2-H]-', '[M+HCOOH-H]-': '[M+CH2O2-H]-', '[M+CHO2]-': '[M+CH2O2-H]-',
    '[M+H-H2O]+': '[M-H2O+H]+', '[M+H-2H2O]+': '[M-2H2O+H]+', '[M-H-H2O]-': '[M-H2O-H]-',
}
_SMILES_IN_COMMENT = re.compile(r'(?:^|["\s;])(?:computed )?SMILES=([^"\s;]+)', re.I)
_NIST = re.compile(r'NIST', re.I)
_NIST_OK = 'GNPS-NIST14-MATCHES'
_PROVENANCE = ('comments', 'comment', 'library', 'contributor', 'origin', 'author', 'db#', 'name', 'synon', 'notes')
PREC_TOL = 0.02


def iter_msp(lines):
    """Records of an msp stream as dicts: lower-cased field names -> raw strings (first occurrence wins), plus
    'mz' and 'intensity' float arrays. Peaks may be one per line or several separated by ';'."""
    rec, mz, it, n_left = {}, [], [], None
    for raw in lines:
        line = raw.strip()
        if not line:
            if rec:
                rec['mz'], rec['intensity'] = np.array(mz, float), np.array(it, float)
                yield rec
            rec, mz, it, n_left = {}, [], [], None
            continue
        if n_left is None:
            key, sep, val = line.partition(':')
            if not sep:
                continue
            key = key.strip().lower()
            if key == 'num peaks':
                n_left = int(float(val.strip() or 0))
            else:
                rec.setdefault(key, val.strip())
            continue
        for part in line.split(';'):
            tok = part.replace(',', ' ').split()
            if len(tok) >= 2:
                try:
                    m, w = float(tok[0]), float(tok[1])
                except ValueError:
                    continue
                mz.append(m); it.append(w)
    if rec:
        rec['mz'], rec['intensity'] = np.array(mz, float), np.array(it, float)
        yield rec


_MGF_KEYS = {'organism': 'library', 'source_instrument': 'instrument_type'}


def _mgf_adduct(name, ionmode):
    """GNPS mgf has no adduct field: it is the last token of NAME ('Caffeine M+H'); the charge sign is IONMODE's."""
    tok = (name or '').split()[-1] if (name or '').split() else ''
    if tok.startswith('['):
        return tok
    if not tok.startswith('M'):
        return None
    return f'[{tok}]' + ('-' if (ionmode or '').lower().startswith('neg') else '+')


def iter_mgf(lines):
    """Records of an mgf stream (GNPS export) as iter_msp-style dicts: lower-cased keys, ORGANISM (the GNPS
    sub-library) as 'library', SOURCE_INSTRUMENT as 'instrument_type', the adduct as 'precursor_type'."""
    rec, mz, it, inside = {}, [], [], False
    for raw in lines:
        line = raw.strip()
        if line == 'BEGIN IONS':
            rec, mz, it, inside = {}, [], [], True
            continue
        if line == 'END IONS':
            if inside:
                rec['mz'], rec['intensity'] = np.array(mz, float), np.array(it, float)
                rec.setdefault('precursor_type', _mgf_adduct(rec.get('name'), rec.get('ionmode')))
                yield rec
            inside = False
            continue
        if not inside or not line:
            continue
        if '=' in line and not line[0].isdigit():
            key, _, val = line.partition('=')
            key = key.strip().lower()
            rec.setdefault(_MGF_KEYS.get(key, key), val.strip())
            if key == 'adduct':
                rec['precursor_type'] = val.strip()
            continue
        tok = line.split()
        if len(tok) >= 2:
            try:
                m, w = float(tok[0]), float(tok[1])
            except ValueError:
                continue
            mz.append(m); it.append(w)


def normalize_adduct(a):
    if not isinstance(a, str):
        return None
    a = a.strip().replace(' ', '')
    if a and not a.startswith('['):
        m = re.fullmatch(r'(M[^\]]*?)([+-])?', a)
        a = f'[{m.group(1)}]' + ('-' if a.endswith('-') else '+') if m else a
    a = _ALIASES.get(a, a)
    return a if a in ADDUCT_DELTA else None


@lru_cache(maxsize=500_000)
def _structure(smiles):
    """(formula, monoisotopic mass) of a neutral structure; (None, reason) otherwise."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None, 'smiles'
    if Chem.GetFormalCharge(mol) != 0 or '.' in smiles:
        return None, 'charged'
    formula = CalcMolFormula(mol)
    mass = formula_mass(formula)
    return (formula, mass) if mass is not None else (None, 'formula')


def _first(rec, *keys):
    for k in keys:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def normalize_record(rec: dict, source: str):
    """(row, None) with LIBRARY_COLUMNS, or (None, reason) when the record is not usable."""
    prov = ' '.join(str(rec.get(k, '')) for k in _PROVENANCE)
    if _NIST.search(prov.replace(_NIST_OK, '')):
        return None, 'nist'
    level = _first(rec, 'spectrum_type', 'ms_level', 'mslevel')
    if level and level.upper().replace('MS', '').strip() not in ('2', ''):
        return None, 'ms_level'
    inst = (_first(rec, 'instrument_type', 'instrumenttype') or '').upper()
    if re.search(r'(^|[^A-Z])(EI|GC)([^A-Z]|$)', inst):
        return None, 'ei'
    smiles = _first(rec, 'smiles')
    if smiles is None:
        m = _SMILES_IN_COMMENT.search(_first(rec, 'comments', 'comment') or '')
        smiles = m.group(1) if m else None
    if smiles is None:
        return None, 'smiles'
    formula, mass = _structure(smiles)
    if formula is None:
        return None, mass
    adduct = normalize_adduct(_first(rec, 'precursor_type', 'precursortype', 'adduct'))
    if adduct is None:
        return None, 'adduct'
    mz, it = np.asarray(rec.get('mz', []), float), np.asarray(rec.get('intensity', []), float)
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return None, 'no_peaks'
    theo = mass + ADDUCT_DELTA[adduct]
    try:
        prec = float(_first(rec, 'precursormz', 'precursor_mz', 'pepmass') or theo)
    except ValueError:
        prec = theo
    if abs(prec - theo) > PREC_TOL:
        return None, 'precursor_mismatch'
    return {'ms2_mzs': mz, 'ms2_normalized_intensities': it / it.max(), 'precursor_mz': prec, 'adduct': adduct,
            'ionization_mode': 'negative' if adduct.endswith('-') else 'positive', 'normalized_smiles': smiles,
            'molecular_formula': formula, 'ingest_lib': source}, None
