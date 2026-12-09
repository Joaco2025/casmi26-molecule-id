"""Checklist of the Kaggle submission rule (CLAUDE.md, "Kaggle") for one candidate, in one pass.

Reads only what earlier jobs already wrote (staged assets, trained model, logs, the Δ report, reports/lb_log.md) and
writes reports/verify/<version>[_N].md + .json (never overwrites). Standard library only; nothing heavy runs here.

Checks (status OK / FAIL / PENDING / INFO):
  tests            pytest log: N passed, 0 failed, 0 errors
  code_parity      assets/code/{casmi,scripts} == repo casmi/, scripts/ (byte by byte, both directions for casmi/)
  model_parity     every file of --model == assets/ltr_gen/<same path>
  local_inference  infer.py --local log: `submission valid`, rows, no unexpected WARNING, ran with --model
  prior_parity     the `prior:` the run printed == the model's prior.json
  timing           local seconds x slowdown <= budget x margin (Kaggle measured 3.7x-8.7x slower than yuca; fase3h 5,217 vs 597 s)
  motive           Δ vs the BEST submitted (lb_log): some harness class with IC lower bound > 0 and no guard class
                   (c1, c2 popular) with IC upper bound < 0; or --diagnostic "<decision>" (max 1 per UTC day)
  not_repeated     version not already scored, and assets content differs from every scored version on disk
  registered       lb_log has a row naming this assets version (written before sending)
  reserve          rows of today (UTC; scored or pending, not this one) < 3: keeps 2 of the 5 daily for the user
  kernel_log       Kaggle kernel log: `submission valid`, same ranker and prior as local, within budget
                   (PENDING until --kernel-log is given)

Verdict: any FAIL -> NO LISTO; else kernel_log PENDING -> LISTO PARA CORRER EL KERNEL; else LISTO PARA ENVIAR.
Choosing the 2 final submissions stays with the user; this script never submits.

Usage (inside a job, e.g. SCRIPT=scripts/verify_candidate.py ARGS='...' sbatch jobs/casmi_py.slurm):
  verify_candidate.py --assets kaggle/assets/V --model data/artifacts/M --infer-log logs/inf_J.out \
      --tests-log logs/t-full_J.out --delta reports/lessons/X.json --delta-ref V_BEST [--kernel-log runs/J/...log]
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

OK, FAIL, PENDING, INFO = 'OK', 'FAIL', 'PENDING', 'INFO'
ICON = {OK: '✅', FAIL: '❌', PENDING: '⏳', INFO: 'ℹ️'}
VERDICT_NO = 'NO LISTO'
VERDICT_PUSH = 'LISTO PARA CORRER EL KERNEL'
VERDICT_SUBMIT = 'LISTO PARA ENVIAR'

HARNESS_DEFAULT = 'v2h:c1,v2h:c2,v2h:c2b,v2h:c3,v31:c1,v31:c2p,v31:c2q,v31:c3'
GUARD_DEFAULT = 'v2h:c1,v31:c1,v2h:c2'
# Known-benign: the kernel prints it when the ltr booster predates the saved weights; fase3g's "clean" log had it.
ALLOWED_WARNINGS_DEFAULT = 'ltr model has no recorded weights/tau'
SKIP_FINGERPRINT = {'dataset-metadata.json', 'SOURCES.md'}
BIG = 64 << 20
VERSION_RE = re.compile(r'v20\d{2}-?\d{2}-?\d{2}[A-Za-z0-9-]*')


# --------------------------------------------------------------------------- parsers

def _log_lines(text: str) -> list[str]:
    """Plain log lines; a Kaggle kernel log (JSON list of {stream_name, data}) is unpacked first."""
    s = text.lstrip()
    if s.startswith('['):
        try:
            text = ''.join(str(e.get('data', '')) for e in json.loads(s))
        except (ValueError, AttributeError):
            pass
    return text.splitlines()


def parse_infer_log(text: str) -> dict:
    out = {'valid': False, 'rows': None, 'seconds': None, 'prior': None, 'ranker': None, 'commit': None,
           'ltr_gen': None, 'warnings': []}
    for line in _log_lines(text):
        if 'submission valid' in line:
            out['valid'] = True
        if m := re.search(r'rows=(\d+) seconds=(\d+)', line):
            out['rows'], out['seconds'] = int(m[1]), int(m[2])
        if (m := re.search(r'prior: (\{.*?\})', line)) and out['prior'] is None:
            try:
                out['prior'] = ast.literal_eval(m[1])
            except (ValueError, SyntaxError):
                out['prior'] = m[1]
        if (m := re.search(r'\branker=(\S+)', line)) and out['ranker'] is None:
            out['ranker'] = m[1]
        if line.startswith('job=') and (m := re.search(r'commit=(\S+)', line)):
            out['commit'] = out['commit'] or m[1]
            if m2 := re.search(r'ltr_gen=(\S+)', line):
                out['ltr_gen'] = out['ltr_gen'] or m2[1]
        if 'WARNING' in line or 'analogs DISABLED' in line:
            w = line[line.find('WARNING'):] if 'WARNING' in line else line.strip()
            if w.strip() not in out['warnings']:
                out['warnings'].append(w.strip())
    return out


def parse_tests_log(text: str) -> dict:
    out = {'passed': 0, 'failed': 0, 'errors': 0, 'commit': None}
    for line in text.splitlines():
        if line.startswith('job=') and (m := re.search(r'commit=(\S+)', line)):
            out['commit'] = m[1]
        if re.search(r'\d+ (passed|failed)', line) and ' in ' in line:
            for n, kind in re.findall(r'(\d+) (passed|failed|errors?)\b', line):
                key = 'errors' if kind.startswith('error') else kind
                out[key] = int(n)
    return out


def parse_lb_log(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if not re.match(r'\|\s*20\d{2}-\d{2}-\d{2}', line):
            continue
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        score = None
        if len(cells) >= 5 and (m := re.fullmatch(r'\**([0-9]*\.[0-9]+)\**', cells[4])):
            score = float(m[1])
        rows.append({'date': cells[0][:10], 'ref': cells[1], 'score': score, 'text': line,
                     'versions': sorted(set(VERSION_RE.findall(line))),
                     'diagnostic': bool(re.search(r'diagn[oó]stico', line, re.I))})
    return rows


def best_submitted(rows: list[dict]) -> dict | None:
    scored = [r for r in rows if r['score'] is not None and not r['diagnostic']]
    return max(scored, key=lambda r: r['score']) if scored else None


# --------------------------------------------------------------------------- file helpers

def _files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tree_diff(a: Path, b: Path) -> dict:
    fa, fb = _files(Path(a)), _files(Path(b))
    common = sorted(set(fa) & set(fb))
    return {'changed': [k for k in common if fa[k].stat().st_size != fb[k].stat().st_size or _sha(fa[k]) != _sha(fb[k])],
            'only_a': sorted(set(fa) - set(fb)), 'only_b': sorted(set(fb) - set(fa))}


def fingerprint(assets: Path) -> str:
    """Content hash of a staged assets dir (big files by size only; metadata files that name the version skipped)."""
    h = hashlib.sha256()
    for rel, p in _files(Path(assets)).items():
        if Path(rel).name in SKIP_FINGERPRINT:
            continue
        size = p.stat().st_size
        h.update(f'{rel}\0{size}\0'.encode())
        h.update((_sha(p) if size <= BIG else 'big').encode())
    return h.hexdigest()


def _short(items: list[str], n: int = 5) -> str:
    return ', '.join(items[:n]) + (f' (+{len(items) - n})' if len(items) > n else '')


# --------------------------------------------------------------------------- checks

def check_delta(report: dict, harness: list[str], guard: list[str], key: str) -> tuple[str, str]:
    by = report.get('by_class', {})
    missing = [c for c in harness + guard if c not in by or key not in by[c]]
    if missing:
        return FAIL, f'faltan clases en el reporte Δ: {", ".join(missing)}'
    fmt = lambda c: f'{c} {by[c][key]["diff"]:+.3f} [{by[c][key]["lo"]:+.3f}, {by[c][key]["hi"]:+.3f}]'  # noqa: E731
    pos = [c for c in harness if by[c][key]['lo'] > 0]
    worse = [c for c in guard if by[c][key]['hi'] < 0]
    detail = f'IC > 0: {", ".join(fmt(c) for c in pos) or "ninguna"}; guardas: {"; ".join(fmt(c) for c in guard)}'
    if not pos:
        return FAIL, 'ninguna clase del arnés con IC > 0. ' + detail
    if worse:
        return FAIL, f'empeora {", ".join(worse)} (IC < 0). ' + detail
    return OK, detail


def check_timing(seconds: float | None, slowdown: float, budget_s: float, margin: float) -> tuple[str, str]:
    if seconds is None:
        return FAIL, 'el log local no trae `seconds=`'
    proj, cap = seconds * slowdown, budget_s * margin
    status = OK if proj <= cap else FAIL
    return status, f'{seconds:.0f} s en yuca × {slowdown:g} = {proj:,.0f} s proyectados en Kaggle (tope {cap:,.0f} s)'


def _unexpected(warnings: list[str], allowed: list[str]) -> list[str]:
    return [w for w in warnings if not any(a and a in w for a in allowed)]


def _load_prior(model: Path):
    p = model / 'prior.json'
    return json.loads(p.read_text()) if p.exists() else {}


def verify(a: argparse.Namespace) -> dict:
    repo, assets, model = Path(a.repo), Path(a.assets), Path(a.model)
    version = assets.name
    harness = [c for c in a.harness_classes.split(',') if c]
    guard = [c for c in a.guard_classes.split(',') if c]
    allowed = [w for w in a.allow_warning.split(';') if w]
    today = a.today or dt.datetime.now(dt.timezone.utc).date().isoformat()
    checks: list[dict] = []
    add = lambda name, status, detail: checks.append({'name': name, 'status': status, 'detail': detail})  # noqa: E731

    # tests
    t = parse_tests_log(Path(a.tests_log).read_text())
    ok = t['passed'] > 0 and t['failed'] == 0 and t['errors'] == 0
    add('tests', OK if ok else FAIL, f'{t["passed"]} passed, {t["failed"]} failed, {t["errors"]} errors '
        f'(commit {t["commit"]}, {Path(a.tests_log).name})')

    # code parity
    problems = []
    for sub in ('casmi', 'scripts'):
        src = repo / 'src' / sub if sub == 'casmi' and (repo / 'src' / sub).is_dir() else repo / sub
        d = tree_diff(assets / 'code' / sub, src)
        problems += [f'{sub}/{x} distinto' for x in d['changed']]
        problems += [f'{sub}/{x} solo en assets' for x in d['only_a']]
        if sub == 'casmi':
            problems += [f'{sub}/{x} falta en assets' for x in d['only_b']]
    add('code_parity', FAIL if problems else OK,
        _short(problems) if problems else 'assets/code/{casmi,scripts} idéntico al repo')

    # model parity
    d = tree_diff(model, assets / 'ltr_gen')
    bad = [f'{x} distinto' for x in d['changed']] + [f'{x} falta en assets' for x in d['only_a']]
    add('model_parity', FAIL if bad else OK,
        _short(bad) if bad else f'{len(_files(model))} archivos de {model.name} idénticos en assets/ltr_gen')

    # local inference
    inf_path = Path(a.infer_log)
    text = inf_path.read_text()
    err = inf_path.with_suffix('.err')
    if err.exists():
        text += '\n' + err.read_text()
    inf = parse_infer_log(text)
    issues = []
    if not inf['valid']:
        issues.append('sin `submission valid`')
    if inf['rows'] != a.rows:
        issues.append(f'rows={inf["rows"]} (se esperaban {a.rows})')
    if unexpected := _unexpected(inf['warnings'], allowed):
        issues.append('WARNING: ' + _short(unexpected, 3))
    if inf['ltr_gen'] and not model.as_posix().rstrip('/').endswith(inf['ltr_gen'].rstrip('/')):
        issues.append(f'el log corrió con ltr_gen={inf["ltr_gen"]}, no con {model.name}')
    add('local_inference', FAIL if issues else OK, '; '.join(issues) if issues else
        f'`submission valid`, rows={inf["rows"]}, ranker={inf["ranker"]}, 0 WARNING inesperados '
        f'(commit {inf["commit"]}, {inf_path.name})')

    # prior parity
    want = _load_prior(model)
    add('prior_parity', OK if inf['prior'] == want else FAIL, f'log: {inf["prior"]}; prior.json: {want}')

    # timing
    add('timing', *check_timing(inf['seconds'], a.slowdown, a.budget_s, a.margin))

    # lb_log based checks
    lb_path = Path(a.lb_log) if a.lb_log else repo / 'reports' / 'lb_log.md'
    rows = parse_lb_log(lb_path.read_text())
    scored_today = [r for r in rows if r['date'] == today and r['score'] is not None]

    # motive
    if a.diagnostic:
        used = [r for r in scored_today if r['diagnostic']]
        add('motive', FAIL if used else OK, f'diagnóstico: «{a.diagnostic}»; ' +
            (f'ya hay uno hoy ({used[0]["ref"]})' if used else 'ninguno usado hoy (UTC)'))
    elif not a.delta:
        add('motive', FAIL, 'falta --delta (o --diagnostic)')
    else:
        best = best_submitted(rows)
        status, detail = check_delta(json.loads(Path(a.delta).read_text()), harness, guard, a.delta_key)
        if best is None:
            status, detail = FAIL, 'lb_log sin submissions puntuadas. ' + detail
        elif a.delta_ref not in best['versions']:
            status = FAIL
            detail = (f'Δ medido contra {a.delta_ref}, pero la mejor enviada es '
                      f'{_short(best["versions"])} ({best["score"]}). ' + detail)
        else:
            detail = f'vs {a.delta_ref} ({best["score"]}): ' + detail
        add('motive', status, detail)

    # not repeated
    scored_versions = sorted({v for r in rows if r['score'] is not None for v in r['versions']})
    if version in scored_versions:
        add('not_repeated', FAIL, f'{version} ya tiene score en lb_log')
    else:
        fp = fingerprint(assets)
        same = [v for v in scored_versions
                if (assets.parent / v).is_dir() and fingerprint(assets.parent / v) == fp]
        add('not_repeated', FAIL if same else OK,
            f'mismo contenido que {_short(same)} (ya enviada)' if same else
            f'contenido distinto de las {sum((assets.parent / v).is_dir() for v in scored_versions)} '
            f'versiones enviadas presentes en disco')

    # registered
    reg = [r for r in rows if version in r['versions']]
    add('registered', OK if reg else FAIL,
        f'fila en {lb_path.name}: {reg[-1]["date"]}, ref {reg[-1]["ref"]}' if reg else
        f'{version} no aparece en {lb_path.name}: anótalo antes de enviar')

    # reserve: scored or pending rows of today, except this candidate's own row. Only as good as lb_log's dates;
    # the authoritative count is `kaggle competitions submissions` (jobs/kaggle_cli.slurm).
    today_rows = [r for r in rows if r['date'] == today and version not in r['versions']]
    n = len(today_rows)
    pend = sum(r['score'] is None for r in today_rows)
    add('reserve', OK if n < a.max_daily else FAIL,
        f'{n} envíos hoy ({today} UTC) en lb_log ({pend} pendientes); este sería el {n + 1}.º '
        f'(tope de Claude: {a.max_daily}). Cuenta oficial: `competitions submissions`')

    # kernel log
    if not a.kernel_log:
        add('kernel_log', PENDING, 'falta el log del kernel en Kaggle (jobs/kaggle_kernel_run.slurm)')
    else:
        k = parse_infer_log(Path(a.kernel_log).read_text())
        issues = []
        if not k['valid']:
            issues.append('sin `submission valid`')
        if unexpected := _unexpected(k['warnings'], allowed):
            issues.append('WARNING: ' + _short(unexpected, 3))
        if k['ranker'] != inf['ranker']:
            issues.append(f'ranker={k["ranker"]} (local: {inf["ranker"]})')
        if k['prior'] != want:
            issues.append(f'prior {k["prior"]} != prior.json {want}')
        if k['seconds'] is not None and k['seconds'] > a.budget_s * a.margin:
            issues.append(f'{k["seconds"]} s supera el tope {a.budget_s * a.margin:,.0f} s')
        add('kernel_log', FAIL if issues else OK, '; '.join(issues) if issues else
            f'`submission valid`, ranker={k["ranker"]}, prior={k["prior"]}, {k["seconds"]} s en Kaggle')

    statuses = [c['status'] for c in checks]
    verdict = VERDICT_NO if FAIL in statuses else VERDICT_PUSH if PENDING in statuses else VERDICT_SUBMIT
    meta = {'version': version, 'model': str(model), 'generated': dt.datetime.now(dt.timezone.utc).isoformat(),
            'today_utc': today, 'diagnostic': a.diagnostic, 'delta': a.delta, 'delta_ref': a.delta_ref}
    return {'checks': checks, 'verdict': verdict, 'meta': meta}


# --------------------------------------------------------------------------- report

def render_markdown(res: dict) -> str:
    m = res['meta']
    lines = [f'# Verificación de candidato: `{m["version"]}`', '',
             f'**Veredicto: {res["verdict"]}**', '',
             f'Generado {m["generated"]} (día UTC {m.get("today_utc", "?")}) por `scripts/verify_candidate.py`. '
             'Elegir las 2 finales sigue siendo decisión del usuario; este script no envía.', '',
             '| | comprobación | detalle |', '|---|---|---|']
    for c in res['checks']:
        detail = str(c['detail']).replace('|', '\\|')
        lines.append(f'| {ICON.get(c["status"], c["status"])} | {c["name"]} | {detail} |')
    return '\n'.join(lines) + '\n'


def write_report(res: dict, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = res['meta']['version']
    path, i = out_dir / f'{base}.md', 1
    while path.exists() or path.with_suffix('.json').exists():
        i += 1
        path = out_dir / f'{base}_{i}.md'
    path.write_text(render_markdown(res))
    path.with_suffix('.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n')
    return path


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    p.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--assets', required=True, help='kaggle/assets/<version> staged for this candidate')
    p.add_argument('--model', required=True, help='trained ltr_gen model dir (data/artifacts/...)')
    p.add_argument('--infer-log', required=True, help='log of infer.py --local on the visible test (.out; .err read too)')
    p.add_argument('--tests-log', required=True, help='log of the full pytest job')
    p.add_argument('--delta', help='Δ report JSON with by_class.<class>.<delta-key>.{diff,lo,hi}')
    p.add_argument('--delta-key', default='cv_none_vs_ref')
    p.add_argument('--delta-ref', default='', help='assets version the Δ was measured against (must be the best sent)')
    p.add_argument('--diagnostic', default='', help='named decision this diagnostic submission resolves')
    p.add_argument('--kernel-log', default='', help='Kaggle kernel log (runs/<job>/kernel_output/*.log)')
    p.add_argument('--lb-log', default='')
    p.add_argument('--harness-classes', default=HARNESS_DEFAULT)
    p.add_argument('--guard-classes', default=GUARD_DEFAULT)
    p.add_argument('--allow-warning', default=ALLOWED_WARNINGS_DEFAULT, help='";"-separated benign substrings')
    p.add_argument('--rows', type=int, default=400)
    p.add_argument('--slowdown', type=float, default=9.0)
    p.add_argument('--budget-s', type=float, default=9 * 3600)
    p.add_argument('--margin', type=float, default=0.8)
    p.add_argument('--max-daily', type=int, default=3)
    p.add_argument('--today', default='', help='UTC date override (tests)')
    p.add_argument('--out-dir', default='', help='default: <repo>/reports/verify')
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    res = verify(a)
    path = write_report(res, Path(a.out_dir) if a.out_dir else Path(a.repo) / 'reports' / 'verify')
    sys.stdout.write(render_markdown(res))
    print(f'\nreport: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
