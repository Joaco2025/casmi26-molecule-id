import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from np2_leak_audit import split_keys  # noqa: E402


def test_split_keys_separates_truths_the_encoder_never_saw():
    parts = split_keys({'0:a': 'AAA', '0:b': 'BBB', '1:c': None, '1:d': 'AAA'}, {'AAA'})
    assert parts == {'unseen': ['0:a', '1:d'], 'seen': ['0:b']}
