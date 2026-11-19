import pytest

from casmi.chem import ADDUCT_DELTA, formula_mass, neutral_mass, ppm


def test_formula_mass_caffeine():
    assert formula_mass('C8H10N4O2') == pytest.approx(194.080376, abs=1e-6)


def test_formula_mass_unknown_element():
    assert formula_mass('C6H6Xx') is None


def test_formula_mass_rejects_charge_and_dots():
    assert formula_mass('C6H6+') is None
    assert formula_mass('C2H6O.H2O') is None


@pytest.mark.parametrize('adduct,mz', [('[M+H]+', 195.087652), ('[M+Na]+', 217.069597),
                                       ('[M-H]-', 193.073100), ('[M+Cl]-', 229.049777),
                                       ('[M+CH2O2-H]-', 239.078579)])
def test_neutral_mass_roundtrip_caffeine(adduct, mz):
    assert neutral_mass(mz, adduct) == pytest.approx(194.080376, abs=2e-6)


def test_all_ten_test_adducts_present():
    assert len(ADDUCT_DELTA) == 10
    assert ADDUCT_DELTA['[M-2H2O+H]+'] == pytest.approx(-35.013853, abs=1e-6)


def test_unknown_adduct_is_none():
    assert neutral_mass(300.0, '[M+Li]+') is None


def test_ppm():
    assert ppm(100.001, 100.0) == pytest.approx(10.0)
