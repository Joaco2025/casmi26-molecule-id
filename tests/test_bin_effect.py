import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from bin_effect import group_keys  # noqa: E402


def test_group_keys_maps_rr_keys_to_bin_labels():
    truth = {('v31', 0, 'h5_0000'): 'IKA', ('v31', 1, 'h5_0003'): 'IKB', ('v31', 0, 'h1_0000'): 'IKC'}
    bins = {'IKA': (0, 0), 'IKB': (5, 2)}
    keys = ['v31:0:h5_0000', 'v31:1:h5_0003', 'v31:0:h1_0000', 'v2h:0:h5_0000']
    g = group_keys(keys, truth, bins, family='v31', cls_prefix='h5_')
    assert g == {'v31:0:h5_0000': 'tani0', 'v31:1:h5_0003': 'tani2'}
    g2 = group_keys(keys, truth, bins, family='v31', cls_prefix='h5_', by='pop')
    assert g2 == {'v31:0:h5_0000': 'pop0-3', 'v31:1:h5_0003': 'pop4-7'}
