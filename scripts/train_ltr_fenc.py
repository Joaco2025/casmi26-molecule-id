"""scripts/train_ltr_frag.py, unmodified, with the formula-conditioned encoder columns (fenc_cos, fenc_tani, fenc_expl
and their *_rel) counted among the encoder features. Same arguments as train_ltr_frag.py; `--data` / `--gen` must be
a dataset written by scripts/fenc_ltr_dataset.py --mode add. The feature lists of casmi.ltr are extended in this
process only (casmi.fencoder_score.patch_ltr_features); no file of the ranker is touched."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from casmi.fencoder_score import patch_ltr_features  # noqa: E402

if __name__ == '__main__':
    patch_ltr_features()
    import train_ltr_frag
    train_ltr_frag.main()
