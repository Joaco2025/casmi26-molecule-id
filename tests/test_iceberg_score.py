import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location('iceberg_score', Path(__file__).resolve().parents[1] / 'scripts/iceberg_score.py')
ice = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ice)


def test_worker_device_cpu_stays_cpu():
    assert ice.worker_device('cpu', 3, 2) == 'cpu'


def test_worker_device_spreads_workers_over_gpus():
    # pool worker identities start at 1
    assert [ice.worker_device('cuda', i, 2) for i in (1, 2, 3, 4)] == ['cuda:0', 'cuda:1', 'cuda:0', 'cuda:1']


def test_worker_device_single_gpu_and_explicit_index():
    assert ice.worker_device('cuda', 5, 1) == 'cuda:0'
    assert ice.worker_device('cuda:1', 1, 2) == 'cuda:1'


def test_worker_device_without_gpu_falls_back_to_cpu():
    assert ice.worker_device('cuda', 1, 0) == 'cpu'


def test_entropy_similarity_identical_and_disjoint():
    a = np.zeros(10); a[2] = 1.0
    b = np.zeros(10); b[5] = 1.0
    assert abs(ice.entropy_similarity(a, a) - 1.0) < 1e-9
    assert abs(ice.entropy_similarity(a, b)) < 1e-9


def test_order_keys_puts_cheapest_molecules_first_when_asked():
    keys = [(0, 'a'), (0, 'b'), (0, 'c')]
    cost = {(0, 'a'): 30, (0, 'b'): 10, (0, 'c'): 20}
    assert ice.order_keys(keys, cost, 'cheap') == [(0, 'b'), (0, 'c'), (0, 'a')]
    assert ice.order_keys(keys, cost, 'input') == keys


def test_cost_counts_candidates_times_distinct_adduct_energy_pairs():
    import pandas as pd
    cands = pd.DataFrame({'smiles': ['C', 'N', 'O']})
    spectra = pd.DataFrame({'adduct': ['[M+H]+', '[M+H]+', '[M+Na]+'],
                            'collision_energy_ev': [[10.0, 20.0], [20.0], [None]]})
    assert ice.molecule_cost(cands, spectra) == 3 * 2     # ([M+H]+,10), ([M+H]+,20); Na has no energy


def test_gpu_count_parses_nvidia_smi_list():
    txt = 'GPU 0: Tesla T4 (UUID: GPU-a)\nGPU 1: Tesla T4 (UUID: GPU-b)\n'
    assert ice.gpu_count(txt) == 2
    assert ice.gpu_count('') == 0


def test_worker_env_pins_one_physical_gpu_seen_as_cuda0():
    # a worker on the second GPU must see only that GPU: ops that default to cuda:0 stay on its own device
    assert ice.worker_env('cuda', 2, 2) == ({'CUDA_VISIBLE_DEVICES': '1'}, 'cuda:0', 'cuda:1')
    assert ice.worker_env('cuda', 3, 2) == ({'CUDA_VISIBLE_DEVICES': '0'}, 'cuda:0', 'cuda:0')
    assert ice.worker_env('cpu', 1, 2) == ({}, 'cpu', 'cpu')
    assert ice.worker_env('cuda', 1, 0) == ({}, 'cpu', 'cpu')
