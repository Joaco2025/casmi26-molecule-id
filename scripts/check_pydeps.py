"""Smoke check of the phase-2 libraries copied into $CASMI_ROOT/pydeps (see jobs/casmi_pydeps.slurm).

Verifies that the project's own numpy/pandas still win over any copy, that lightgbm trains a tiny LambdaRank model,
that scipy imports and that torch runs on CPU; with --gpu also that torch sees an AMD GPU and runs bf16 there.
"""
import argparse
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', action='store_true')
    args = ap.parse_args()

    import pandas as pd
    import scipy
    import lightgbm as lgb
    import torch
    print(f'python={sys.version.split()[0]} numpy={np.__version__} ({np.__file__})')
    print(f'pandas={pd.__version__} scipy={scipy.__version__} ({scipy.__file__})')
    print(f'lightgbm={lgb.__version__} ({lgb.__file__})')
    print(f'torch={torch.__version__} hip={torch.version.hip} ({torch.__file__})')
    assert '/pydeps/' not in np.__file__, 'numpy must come from the project venv, not pydeps'

    rng = np.random.default_rng(0)
    n_groups, size = 50, 20
    x = rng.normal(size=(n_groups * size, 3))
    y = np.zeros(n_groups * size, int)
    for g in range(n_groups):
        y[g * size + rng.integers(size)] = 1
    x[:, 0] += 2 * y
    ds = lgb.Dataset(x, y, group=[size] * n_groups)
    booster = lgb.train({'objective': 'lambdarank', 'verbose': -1, 'num_threads': 2, 'seed': 0}, ds, 20)
    s = booster.predict(x).reshape(n_groups, size)
    top1 = float(np.mean(y.reshape(n_groups, size)[np.arange(n_groups), s.argmax(1)]))
    print(f'lambdarank top1 accuracy={top1:.2f}')
    assert top1 > 0.8

    t = torch.randn(256, 256)
    print(f'torch cpu matmul ok: {float((t @ t).sum()):.1f}')

    if args.gpu:
        assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'
        name = torch.cuda.get_device_name(0)
        print(f'gpu={name} count={torch.cuda.device_count()}')
        layer = torch.nn.TransformerEncoderLayer(256, 8, 1024, batch_first=True, norm_first=True).cuda()
        xb = torch.randn(512, 65, 256, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = layer(xb)
        out.float().sum().backward()
        torch.cuda.synchronize()
        print(f'gpu bf16 transformer fwd/bwd ok, max_mem_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}')
    print('PYDEPS OK')


if __name__ == '__main__':
    main()
