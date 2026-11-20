"""LAPTOP: build one zip with everything yuca needs, laid out as casmi26/{code,bundle,data}.

    .venv/bin/python deploy/yuca/make_zip.py [--out dist/casmi26_yuca.zip]

code/   git-tracked files + .git (history) + vendor/ + research raw material, plus the yuca guardrail installed
        in code/.claude/ (settings.json + hooks/) — only inside the zip, so the laptop session is unaffected.
bundle/ offline environment from deploy/yuca/stage_bundle.sh (portable Python 3.12, uv, wheelhouse).
data/   competition files + COCONUT + SOURCES.md. PubChem sources are not included (see docs/CONTEXTO_YUCA.md).
"""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORED = {'.parquet', '.gz', '.whl', '.zip', '.npy', '.png', '.jpg', '.tar', '.xz', '.bz2'}
CODE_EXTRA = ['.git', 'vendor', 'research/notebooks', 'research/forum', 'research/metric', 'research/core_engine',
              'research/notebook_sources.txt', 'research/kernels_scoreDescending.csv', 'research/kernels_voteCount.csv',
              'reports/lb_log.md']
DATA = ['train.parquet', 'test.parquet', 'sample_submission.csv', 'external/coconut_lite.csv.gz',
        'external/SOURCES.md']
SKILL = ROOT / '.claude/skills/yuca-hpc-ops'


def tracked_files() -> list:
    out = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True, check=True).stdout
    return [p for p in out.decode().split('\0') if p]


def walk(rel: str):
    p = ROOT / rel
    if p.is_file():
        yield p
    elif p.is_dir():
        yield from (f for f in sorted(p.rglob('*')) if f.is_file() and '__pycache__' not in f.parts)


def add(z: zipfile.ZipFile, src: Path, arc: str) -> int:
    kind = zipfile.ZIP_STORED if src.suffix in STORED else zipfile.ZIP_DEFLATED
    z.write(src, arc, compress_type=kind)
    return src.stat().st_size


def guardrail_settings() -> str:
    s = json.loads((SKILL / 'assets/settings.json').read_text())
    for group in s['hooks']['PreToolUse']:
        for h in group['hooks']:
            h['command'] = 'python3'  # yuca's login node has python3, not necessarily `python`
    return json.dumps(s, indent=2) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='dist/casmi26_yuca.zip')
    args = ap.parse_args()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = ROOT / 'deploy/yuca/bundle'
    assert (bundle / 'bin/uv').exists(), 'run deploy/yuca/stage_bundle.sh first'
    total = 0
    with zipfile.ZipFile(out, 'w', allowZip64=True) as z:
        seen = set()
        for rel in tracked_files():
            if (ROOT / rel).is_file():
                total += add(z, ROOT / rel, f'casmi26/code/{rel}')
                seen.add(rel)
        for rel in CODE_EXTRA:
            for f in walk(rel):
                r = f.relative_to(ROOT).as_posix()
                if r not in seen:
                    total += add(z, f, f'casmi26/code/{r}')
        z.writestr('casmi26/code/.claude/settings.json', guardrail_settings())
        for name in ('guard_hook.py', 'check_slurm.py'):
            total += add(z, SKILL / 'scripts' / name, f'casmi26/code/.claude/hooks/{name}')
        for f in walk('deploy/yuca/bundle'):
            total += add(z, f, 'casmi26/bundle/' + f.relative_to(bundle).as_posix())
        for rel in DATA:
            total += add(z, ROOT / 'data' / rel, f'casmi26/data/{rel}')
        total += add(z, ROOT / 'deploy/yuca/ARRANQUE_YUCA.md', 'casmi26/ARRANQUE_YUCA.md')
    print(f'{out} files={len(zipfile.ZipFile(out).namelist())} raw={total / 1e9:.2f} GB '
          f'zip={out.stat().st_size / 1e9:.2f} GB')


if __name__ == '__main__':
    main()
