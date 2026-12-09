"""Smoke of the FIORA install of jobs/casmi_fiora_fetch.slurm: puts FIORA's source tree and the node-local --target
dir AFTER the .venv site-packages (so .venv's numpy/pandas/rdkit and pydeps' torch win), checks the imports and runs
FIORA's own CLI on its README example, timing it.

  FIORA_SRC=<extracted repo> FIORA_EXTRA=<pip --target dir> python -I scripts/fiora_smoke.py <input.csv> <out.mgf>"""
import importlib
import os
import sys
import time


def main():
    sys.path.extend([os.environ['FIORA_SRC'], os.environ['FIORA_EXTRA']])
    for m in ['numpy', 'pandas', 'rdkit', 'torch', 'torch_geometric', 'lightning_fabric', 'torchmetrics',
              'spectrum_utils', 'fiora', 'fiora.cli.predict']:
        try:
            mod = importlib.import_module(m)
            print('OK  ', m, getattr(mod, '__version__', ''), getattr(mod, '__file__', ''), flush=True)
        except Exception as e:   # noqa: BLE001  report every failing import, then go on
            print('FAIL', m, type(e).__name__, str(e)[:400], flush=True)
    from fiora.cli.predict import main as predict_main
    sys.argv = ['fiora-predict', '-i', sys.argv[1], '-o', sys.argv[2]]
    t0 = time.time()
    predict_main()
    print(f'example predicted in {time.time() - t0:.1f}s', flush=True)
    with open(sys.argv[-1]) as f:
        print(''.join(f.readlines()[:40]))


if __name__ == '__main__':
    main()
