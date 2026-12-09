"""Kaggle GPU image probe (no datasets, no internet): what the ICEBERG stage can build on.

Prints Python, torch / CUDA / GPU, the packages ms-pred needs, other interpreters and the machine size. It downloads
and installs nothing."""
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

T0 = time.time()


def sh(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        return (r.stdout + r.stderr).strip()
    except Exception as e:   # noqa: BLE001
        return f'{type(e).__name__}: {e}'


print('PROBE python', sys.version.replace('\n', ' '), platform.platform(), flush=True)
print('PROBE cpus', os.cpu_count(), 'mem', sh("free -g | sed -n 2p"), flush=True)
print('PROBE disk', sh('df -h /kaggle/working /tmp | tail -n 2'), flush=True)
print('PROBE nvidia-smi', sh('nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv'), flush=True)
print('PROBE nvcc', sh('ls -d /usr/local/cuda* 2>/dev/null; which nvcc; nvcc --version | tail -n 2'), flush=True)
print('PROBE pythons', sh('ls /usr/bin/python3* /usr/local/bin/python3* /opt/conda/bin/python* 2>/dev/null; which conda uv mamba cmake gcc g++'), flush=True)
info = {}
for m in ['torch', 'torchvision', 'numpy', 'pandas', 'pyarrow', 'scipy', 'sklearn', 'rdkit', 'dgl', 'torch_scatter',
          'torch_geometric', 'pytorch_lightning', 'lightning', 'torchdata', 'pygmtools', 'LinSATNet', 'omegaconf',
          'einops', 'pathos', 'h5py', 'yaml', 'tqdm', 'lightgbm', 'msbuddy', 'pydantic', 'numba', 'networkx']:
    try:
        mod = importlib.import_module(m)
        info[m] = getattr(mod, '__version__', 'ok')
    except Exception as e:   # noqa: BLE001
        info[m] = f'MISSING {type(e).__name__}: {str(e)[:120]}'
print('PROBE modules', json.dumps(info), flush=True)
try:
    import torch
    print('PROBE torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(),
          'available', torch.cuda.is_available(), 'count', torch.cuda.device_count(),
          'arch', torch.cuda.get_arch_list(), 'cxx11abi', torch._C._GLIBCXX_USE_CXX11_ABI, flush=True)
    if torch.cuda.is_available():
        print('PROBE device', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)
        x = torch.randn(4096, 4096, device='cuda')
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            y = x @ x
        torch.cuda.synchronize()
        print(f'PROBE matmul 20x4096^2 {time.time() - t:.3f}s', flush=True)
except Exception as e:   # noqa: BLE001
    print('PROBE torch FAILED', type(e).__name__, e, flush=True)
print('PROBE pip', sh(f'{sys.executable} -m pip list 2>/dev/null | grep -i -E "torch|dgl|scatter|lightning|nvidia|cuda|rdkit"'), flush=True)
print('PROBE site', sh(f'{sys.executable} -c "import site; print(site.getsitepackages())"'), flush=True)
print(f'PROBE done {time.time() - T0:.0f}s', flush=True)
open('/kaggle/working/probe_done.txt', 'w').write('ok\n')
