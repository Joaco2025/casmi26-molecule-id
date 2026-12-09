"""kaggle/inference/infer.py with the clean mass error (reports/lessons/mass_leak_2026-11-30.md), WITHOUT editing
casmi/ or infer.py: when MASS_CLEAN=1 the rows the FINAL ranker scores get mass_err_ppm := one value per formula,
rounded to 0.01 ppm (mass_leak_audit.sanitize_mass_err, the rule of the clean exports). The first-stage ranker
(topn_ranker, which picks the fragment top-N) keeps the raw values, as in the exports the clean model was trained on.
The patch wraps casmi.gen_rank._with_twins, the step right before model.predict in casmi.gen_rank.score_order; the
forked ranking workers inherit it. MASS_CLEAN unset: production behaviour, byte for byte.

  MASS_CLEAN=1 infer_massclean.py <infer.py arguments>
"""
import os

os.environ['OMP_NUM_THREADS'] = '1'   # as infer.py: no OpenMP pool before the ranking workers fork

import runpy  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))


def clean_frame(df):
    """Copy of one molecule's scoring frame with the clean mass error (rows grouped by formula only)."""
    from mass_leak_audit import formula_groups, sanitize_mass_err
    if 'mass_err_ppm' not in df.columns or 'formula' not in df.columns or not len(df):
        return df
    out = df.copy()
    out['mass_err_ppm'] = sanitize_mass_err(df['mass_err_ppm'].to_numpy(float), formula_groups(df[['formula', 'mass_err_ppm']]))
    return out


def install():
    import casmi.gen_rank as gr
    orig = gr._with_twins

    def _with_twins_massclean(df, model):
        return clean_frame(orig(df, model))

    gr._with_twins = _with_twins_massclean
    print('mass_clean: final-ranker mass_err_ppm sanitised (one value per formula, 0.01 ppm)', file=sys.stderr, flush=True)


if __name__ == '__main__':
    if os.environ.get('MASS_CLEAN') == '1':
        install()
    infer = ROOT / 'kaggle' / 'inference' / 'infer.py'
    sys.argv = [str(infer)] + sys.argv[1:]
    runpy.run_path(str(infer), run_name='__main__')
