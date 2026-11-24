"""Monoisotopic masses, adduct table and neutral-mass conversion (all ions are z = 1)."""
import re

MONO = {
    'H': 1.00782503207, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956,
    'P': 30.97376163, 'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268,
    'Br': 78.9183371, 'I': 126.904473, 'Si': 27.9769265325, 'B': 11.0093054,
    'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668,
}

ADDUCT_DELTA = {
    '[M+H]+': 1.007276,
    '[M+NH4]+': 18.033826,
    '[M-H2O+H]+': -17.003288,
    '[M-2H2O+H]+': -35.013853,
    '[M+Na]+': 22.989221,
    '[M+K]+': 38.963158,
    '[M-H]-': -1.007276,
    '[M-H2O-H]-': -19.017841,
    '[M+CH2O2-H]-': 44.998203,
    '[M+Cl]-': 34.969401,
}

_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(formula):
    if not isinstance(formula, str) or not formula or any(c in formula for c in '+-.'):
        return None
    tokens = _TOKEN.findall(formula)
    if ''.join(e + n for e, n in tokens) != formula:
        return None
    mass = 0.0
    for element, count in tokens:
        if element not in MONO:
            return None
        mass += MONO[element] * (int(count) if count else 1)
    return mass


def neutral_mass(precursor_mz: float, adduct: str):
    delta = ADDUCT_DELTA.get(adduct)
    return None if delta is None else precursor_mz - delta


def ppm(a: float, b: float) -> float:
    return (a - b) / b * 1e6
