import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from build_iceberg_tims import ce_label, pick_spectra, single_ce, spectrum_text  # noqa: E402


def test_single_ce_accepts_scalars_and_one_element_lists_only():
    assert single_ce(20.0) == 20.0
    assert single_ce(np.array([40.0])) == 40.0
    assert single_ce([20.0, 40.0]) is None
    assert single_ce(None) is None and single_ce(float('nan')) is None


def test_pick_spectra_prefers_distinct_energies():
    df = pd.DataFrame({'ident': ['A'] * 4 + ['B'], 'ce': [20, 20, 20, 40, 10], 'x': range(5)})
    p = pick_spectra(df, per_structure=2, seed=0)
    assert sorted(p.loc[p['ident'] == 'A', 'ce']) == [20, 40]
    assert len(p[p['ident'] == 'B']) == 1


def test_spectrum_text_format():
    t = spectrum_text('s1', 'C6H6', 79.05, '[M+H]+', 'IK', 'c1ccccc1', 'QTOF', 20.0, [51.0, 77.0], [0.5, 1.0])
    assert t.startswith('#compound s1\n#formula C6H6\n')
    assert '\n\n>collision 20 eV\n51.0 0.5\n77.0 1.0\n' in t
    assert ce_label(12.5) == '12.5'
