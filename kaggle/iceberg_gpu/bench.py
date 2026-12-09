"""ICEBERG on the Kaggle GPU: environment + timing + parity run (docs/gcons_apuesta_gpu.md, steps 1 and 4).

The image runs Python 3.13 with torch 2.11+cu130, for which no CUDA build of DGL exists. A py3.12 / CUDA 12.4 stack
(torch 2.4.0+cu124, torch-scatter pt24cu124, dgl 2.4.0 cu124 from the DGL team's conda channel; sources approved by
the user on 2026-11-27, downloaded by jobs/casmi_py312_cu124_wheels.slurm) is set up offline for the image's
/usr/bin/python3.12 in a separate venv, and ICEBERG runs there in a subprocess; the image's own Python never imports it.
(v1 of this kernel tried to download the stack inside Kaggle: data.dgl.ai refused TLS and the network was too slow.)

Input: the datasets casmi26-iceberg-msg (jobs/kaggle_iceberg_dataset.slurm) and casmi26-py312-cu124-wheels.
Output: /kaggle/working/out/<run>/ (scores.parquet + .json of scripts/iceberg_score.py), one 'BENCH {...}' line per run."""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
PY312 = '/usr/bin/python3.12'
VENV = Path('/tmp/py312')
WORK = Path('/kaggle/working')


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def run(cmd, timeout=3600, env=None, check=False):
    log('$', ' '.join(map(str, cmd))[:400])
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, env=env)
    out = (r.stdout + r.stderr).strip()
    if out:
        print('\n'.join(out.splitlines()[-40:]), flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f'failed ({r.returncode}): {cmd[:4]}')
    return r.returncode, out


def dataset_dir() -> Path:
    """Folder of casmi26-iceberg-msg, with its zipped subfolders (--dir-mode zip) extracted under /tmp/ice."""
    hits = sorted(glob.glob('/kaggle/input/**/SHA256SUMS', recursive=True), key=len)
    hits = [Path(h).parent for h in hits if (Path(h).parent / 'dataset-metadata.json').exists()
            or (Path(h).parent / 'scripts').exists() or (Path(h).parent / 'scripts.zip').exists()]
    if not hits:
        raise SystemExit('dataset casmi26-iceberg-msg not found under /kaggle/input')
    src, dst = hits[0], Path('/tmp/ice')
    for name in ('src', 'scripts', 'subset', 'ICEBERG_2.1_msg_all'):
        if (src / name).is_dir():
            if not (dst / name).exists():
                shutil.copytree(src / name, dst / name)
        elif (src / f'{name}.zip').exists():
            with zipfile.ZipFile(src / f'{name}.zip') as z:
                z.extractall(dst / name)
            inner = dst / name / name
            if inner.is_dir():   # zip that holds the folder itself
                tmp = dst / f'_{name}'
                inner.rename(tmp)
                shutil.rmtree(dst / name)
                tmp.rename(dst / name)
    log('dataset', src, '->', sorted(os.listdir(dst)))
    return dst


def wheel_dir() -> Path:
    """Folder of the offline py3.12/cu124 stack (dataset casmi26-py312-cu124-wheels, marker py312_cu124.txt)."""
    found = sorted(glob.glob('/kaggle/input/**/py312_cu124.txt', recursive=True), key=len)
    if not found:
        raise SystemExit('offline stack casmi26-py312-cu124-wheels (py312_cu124.txt) not attached')
    log('offline stack', Path(found[0]).parent)
    return Path(found[0]).parent


def setup_venv(wheels: Path) -> Path:
    """Same build as infer.py (py312_build_cmd, uv branch): wheels --no-deps, then the dglteam conda dgl."""
    src = wheels
    py = VENV / 'bin' / 'python'
    import re   # Kaggle drops the "+" of local versions in dataset file names (infer.wheel_name)
    fixed = Path("/tmp/py312_wheels")
    fixed.mkdir(exist_ok=True)
    for p in wheels.iterdir():
        if p.suffix == ".whl" or p.name.endswith(".tar.bz2"):
            name = re.sub(r"^([A-Za-z0-9_.]+?-\d+(?:\.\d+)*)((?:pt\d+)?cu\d+)-", r"\1+\2-", p.name) if p.suffix == ".whl" else p.name
            if not (fixed / name).exists():
                (fixed / name).symlink_to(p)
    wheels = fixed
    whl = sorted(str(p) for p in wheels.glob('*.whl'))
    run(['uv', 'venv', '--python', PY312, VENV], check=True)
    run(['uv', 'pip', 'install', '--python', py, '--no-index', '--no-deps', *whl], timeout=1800, check=True)
    site = VENV / 'lib' / 'python3.12' / 'site-packages'
    for p in sorted(wheels.glob('dgl-*.tar.bz2')):
        run(['tar', '-xjf', p, '-C', site, '--strip-components=3', 'lib/python3.12/site-packages'], check=True)
    # Kaggle unpacks an uploaded .tar.bz2: the conda dgl may be a folder in the dataset (infer.dgl_site_trees)
    trees = sorted({str(p.parent.parent) for p in Path(src).rglob('dgl/__init__.py') if p.parent.parent.name == 'site-packages'})
    log('dgl in the dataset:', trees or 'no extracted tree', [p.name for p in Path(src).iterdir() if 'dgl' in p.name])
    if trees:
        (site / 'casmi_dgl.pth').write_text('\n'.join(trees) + '\n')
    return py


CHECK = r'''
import json, time, torch, dgl, torch_scatter
d = {"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available(),
     "n_gpu": torch.cuda.device_count(), "dgl": dgl.__version__, "torch_scatter": torch_scatter.__version__}
g = dgl.graph(([0, 1, 2], [1, 2, 0])).to("cuda")
g.ndata["h"] = torch.ones(3, 4, device="cuda")
g.update_all(dgl.function.copy_u("h", "m"), dgl.function.sum("m", "s"))
d["dgl_cuda_ok"] = bool(g.ndata["s"].sum().item() == 12)
d["scatter_cuda_ok"] = bool(torch_scatter.scatter_add(torch.ones(4, device="cuda"), torch.tensor([0, 0, 1, 1], device="cuda")).sum().item() == 4)
from ms_pred.iceberg import joint_model  # noqa: F401
d["ms_pred_import"] = True
print("ENVCHECK " + json.dumps(d))
'''


def main():
    ds = dataset_dir()
    wheels = wheel_dir()
    py = setup_venv(wheels)
    env = dict(os.environ, PYTHONPATH=str(ds / 'src'), DGLBACKEND='pytorch', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MPLCONFIGDIR='/tmp/mpl', PYTHONNOUSERSITE='1')
    code, out = run([py, '-c', CHECK], env=env, timeout=600)
    if code:
        raise SystemExit('environment check failed')
    ck = [ds / 'ICEBERG_2.1_msg_all' / p / 'best.ckpt' for p in ('gen', 'inten_contr')]
    runs = json.loads(os.environ.get('ICE_RUNS', '[]')) or [
        dict(name='cuda_w2_b16_top50', device='cuda', workers=2, batch=16, top=50),   # one worker per T4: parity set
        dict(name='cuda_w4_b16_top50', device='cuda', workers=4, batch=16, top=50),   # two per T4
        dict(name='cuda_w4_b32_top50', device='cuda', workers=4, batch=32, top=50),   # batching
        dict(name='cuda_w1_b16_top50', device='cuda', workers=1, batch=16, top=50)]   # one T4 alone
    for r in runs:
        out_dir = WORK / 'out' / r['name']
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [py, ds / 'scripts' / 'iceberg_score.py', '--topn', ds / 'subset', '--gen-ckpt', ck[0], '--inten-ckpt', ck[1],
               '--out', out_dir / 'scores.parquet', '--top', r['top'], '--batch', r['batch'], '--workers', r['workers'],
               '--device', r['device']] + (['--limit', r['limit']] if r.get('limit') else [])
        t = time.time()
        code, _ = run(cmd, env=env, timeout=4 * 3600)
        rep = {}
        if (out_dir / 'scores.json').exists():
            rep = json.loads((out_dir / 'scores.json').read_text())
        wall = time.time() - t
        print('BENCH ' + json.dumps({**r, 'exit': code, 'wall_s': round(wall, 1), 'molecules': rep.get('molecules'),
                                     'predictions': rep.get('predictions'), 'scored': rep.get('scored'),
                                     'rows': rep.get('rows'),
                                     'wall_s_per_prediction': round(wall / max(rep.get('predictions') or 1, 1), 4)}),
              flush=True)
    log('done')


if __name__ == '__main__':
    main()
