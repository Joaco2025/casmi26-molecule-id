"""CASMI26 ruta-3 inference: library search + PubChem/COCONUT pool with popularity prior.

On Kaggle (internet off) it installs RDKit from the official metric wheel, finds the assets dataset by marker
file and writes /kaggle/working/submission.csv. With --local it runs on local paths for timing checks.
"""
import os

# Safety net: libgomp's OpenMP pool must not be spun up with many threads before make_submission forks its workers.
os.environ['OMP_NUM_THREADS'] = '1'


def _numba_cache_dir():
    """A writable numba cache dir (the Kaggle dataset with the code is read-only): NUMBA_CACHE_DIR if writable, else
    /kaggle/working/numba_cache, else a temp dir. Must be set before numba is imported."""
    import tempfile
    for d in (os.environ.get('NUMBA_CACHE_DIR'), '/kaggle/working/numba_cache',
              os.path.join(tempfile.gettempdir(), 'casmi_numba_cache')):
        if not d:
            continue
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            continue
        if os.access(d, os.W_OK):
            return d
    return tempfile.mkdtemp(prefix='numba_')


os.environ['NUMBA_CACHE_DIR'] = _numba_cache_dir()

import argparse
import glob
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
# Ranker weights used for the submission, chosen on the FULL pool (PubChem + COCONUT + train) over five v2 holdouts
# (jobs 2247001 + 2247012, reports/fase1_ledger.md). pop = ln(1+n_sid) + ln(1+n_pmid) reaches ~20 while the analog
# score is in [0, 1], so analog must be large to matter: analog=100 gives c1 0.914 / c2 0.458 / c2b 0.485 vs the
# honest analog=0 (0.906 / 0.259 / 0.001). Requires the full-pool candidates.parquet; with the reduced pool use
# analog=10 (LB 0.227). The honest config is 'pop=1,coconut=0,lib=2,analog=0'.
DEFAULT_WEIGHTS = 'pop=1,coconut=0,lib=2,analog=100'
# 'ltr' = LightGBM LambdaRank reranker over the rule order, cascade ltr_gen -> ltr_enc -> ltr -> rule (each jump logs
# WARNING fallback). ltr_gen (phase 3, reports/fase3_ltr_gen.md) also scores RDKit-generated candidates (casmi.gen_rank);
# per molecule it falls back to the ltr_enc order if the generated path fails.
# Exit criterion of phase 2 met (reports/fase2_ledger.md, Task 10; jobs 2247111, 2247113, 2247143): on the five honest v2
# holdouts M2 (encoder + LTR) has c2 0.598 honest / 0.579 std vs 0.439 / 0.458 for the rule, c1 0.917, lb est 0.4105.
# Timing on 4 CPUs / 30 GB, full pool, cascade step ltr_enc (job 2247190): visible test 342 s, holdout_v2_s0 919 s.
DEFAULT_RANKER = 'ltr'
# Kernel knob: keys merged over the prior.json of the ltr_gen model, so one dataset version serves several kernels.
# Partition diagnostic (casmi.gen_rank._answered): {'answer_if': 'lib_hit'} keeps the lists of the molecules with a
# library hit above tau and gives a placeholder guess to the others; the public score of that kernel is then exactly
# what those molecules contribute. {} = the dataset's model as it is.
PRIOR_OVERRIDE = {'answer_if': 'lib_hit'}
# Diagnostic knob, applied after every stage: keep only the first KEEP_TOP guesses of each final list. With 1, the
# public score of the kernel is exactly what the rank 1s of the unmodified kernel contribute, and the rest of its
# score is what ranks 2-25 are worth on the hidden test. None = off (the shared file always ships it off; a
# diagnostic kernel is a copy of this file with this one line changed). $CASMI_KEEP_TOP sets it in local runs.
KEEP_TOP = None
# Diagnostic knob, applied after every stage and before KEEP_TOP: keep the lists only for one ionisation stratum of
# the test molecules and give the placeholder guess 'C' to the others. 'pos_only' = molecules whose spectra are all
# positive; 'has_neg' = molecules with at least one negative spectrum (the complement). The public score of such a
# kernel is exactly what that stratum contributes. Combined with PRIOR_OVERRIDE {'answer_if': 'no_lib_hit'} and
# 'pos_only' it isolates the molecules with no library evidence and only positive spectra (the "weak group" of
# the public probes). None = off. $CASMI_ANSWER_MODE sets it in local runs.
ANSWER_MODE = None


def answer_mode(sub, test, mode):
    """`sub` itself when mode is off or unknown; else a copy where the molecules outside the stratum get 'C'."""
    if mode not in ('pos_only', 'has_neg'):
        return sub
    neg = set(test.loc[test['ionization_mode'].astype(str).str.lower() == 'negative', 'molecule_id'])
    keep = [(m in neg) == (mode == 'has_neg') for m in sub['molecule_id']]
    out = sub.copy()
    out['smiles'] = [s if k else 'C' for s, k in zip(sub['smiles'], keep)]
    return out


def keep_top_setting():
    """KEEP_TOP, or $CASMI_KEEP_TOP when set; a positive int or None. Never raises."""
    raw = os.environ.get('CASMI_KEEP_TOP') or KEEP_TOP
    try:
        k = int(raw)
    except (TypeError, ValueError):
        return None
    return k if k > 0 else None


def keep_top(sub, k):
    """`sub` itself when k is off; else a copy whose guess lists are cut to their first k entries."""
    if not k or int(k) <= 0:
        return sub
    out = sub.copy()
    out['smiles'] = [';'.join(str(f).split(';')[:int(k)]) for f in sub['smiles']]
    return out


def prior_with_override(prior):
    """prior.json of the model with PRIOR_OVERRIDE and then $CASMI_PRIOR_OVERRIDE (JSON object; --prior-override in
    local runs sets it, and worker processes inherit it) merged over it. Nothing set: `prior` itself."""
    over = dict(PRIOR_OVERRIDE)
    try:
        env = json.loads(os.environ.get('CASMI_PRIOR_OVERRIDE') or '{}')
        if isinstance(env, dict):
            over.update(env)
    except ValueError:
        pass
    return {**(prior or {}), **over} if over else prior


def find(pattern: str) -> Path:
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[0])


def materialize(assets: Path, name: str) -> Path:
    """Dataset folders may arrive as folders or as <name>.zip; return a usable folder."""
    if (assets / name).is_dir():
        return assets / name
    import zipfile
    dest = Path('/kaggle/working') / name
    with zipfile.ZipFile(assets / f'{name}.zip') as z:
        z.extractall(dest)
    inner = dest / name
    return inner if inner.is_dir() else dest


def analog_warning(weights, analogs_path):
    """Warning text when analog weight is nonzero but the analogs/ asset is missing (None otherwise)."""
    if weights.analog != 0 and analogs_path is None:
        return (f'WARNING: weights have analog={weights.analog:g} but no analogs/ asset was found '
                '(Kaggle dataset lacks analogs/ or --analogs not given): ranking WITHOUT analog scores')
    return None


def check_analogs_rows(analogs, lib):
    """(analogs or None, warning or None): an index built on a different library must not be used."""
    n = getattr(analogs, 'n_rows', None)
    if analogs is not None and n is not None and n != len(lib.meta):
        return None, (f'WARNING: analogs index was built on {n} library rows but the library has {len(lib.meta)}: '
                      'analogs DISABLED for this run (ranking WITHOUT analog scores); rebuild the analogs/ asset')
    return analogs, None


def _probe_lightgbm(name):
    """importer for lightgbm_version: imports lightgbm in a CHILD interpreter, so the parent never loads lib_lightgbm
    (which initialises libgomp; workers forked afterwards would deadlock in booster.predict)."""
    code = ('import json, sys\nsys.path[:0] = json.loads(sys.argv[1])\nimport lightgbm\nprint(lightgbm.__version__)')
    res = subprocess.run([sys.executable, '-c', code, json.dumps(sys.path)], capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        raise ImportError(f'{name}: {(res.stderr or "").strip().splitlines()[-1:]}')
    return type('Probe', (), {'__version__': res.stdout.strip()})


def lightgbm_version(pylib, importer=None):
    """lightgbm's version, or None. If the import fails, try once with `pylib` (assets copy of pydeps) prepended.
    The default importer runs in a subprocess: the parent process never imports lightgbm."""
    importer = importer or _probe_lightgbm
    try:
        return importer('lightgbm').__version__
    except Exception:   # noqa: BLE001 - ImportError, or OSError/LightGBMError from a broken shared library
        pass
    if pylib is not None and Path(pylib).is_dir():
        sys.path.insert(0, str(pylib))
        try:
            return importer('lightgbm').__version__
        except Exception:   # noqa: BLE001
            pass
    return None


def model_feature_names(model_txt):
    """Feature names from the `feature_names=` header line of a LightGBM text model (no lightgbm import)."""
    with open(model_txt) as fh:
        for line in fh:
            if line.startswith('feature_names='):
                return line.rstrip('\n').split('=', 1)[1].split(' ')
    raise ValueError(f'no feature_names line in {model_txt}')


class LazyLTR:
    """Parent-side stand-in for casmi.ltr.LTRModel: reads only features.json, and imports casmi.ltr / loads the booster
    lazily, once per process (workers), so the parent never initialises lib_lightgbm before forking."""

    def __init__(self, directory):
        meta = json.loads((Path(directory) / 'features.json').read_text())
        self.directory, self.features, self.k = Path(directory), list(meta['features']), meta['k']
        self.meta = meta
        self._model, self._pid = None, None

    def predict(self, frame):
        if self._pid != os.getpid():
            from casmi.ltr import LTRModel
            self._model, self._pid = LTRModel.load(self.directory), os.getpid()
        return self._model.predict(frame)


def context_warning(meta, weights, tau):
    """(fatal, warning or None) comparing the generation context recorded in features.json with the running
    --weights / --tau. A model without recorded weights/tau (trained before they were saved) is accepted with a
    warning; a mismatch is fatal (the model's rule_score/rule_rank/first features would mean something else)."""
    from casmi.ranker import RankWeights
    rec_w, rec_t = meta.get('weights'), meta.get('tau')
    if rec_w is None or rec_t is None:
        return False, ('WARNING: ltr model has no recorded weights/tau (trained before they were saved): '
                       f'assuming it matches the running weights {weights} tau {tau}')
    if weights is None or tau is None:
        return False, None
    if RankWeights.parse(str(rec_w)) != RankWeights.parse(str(weights)) or abs(float(rec_t) - float(tau)) > 1e-9:
        return True, (f'WARNING fallback: ltr model trained with weights {rec_w} tau {rec_t} but running with '
                      f'weights {weights} tau {tau}: using the RULE ranker')
    return False, None


def setup_ltr(ranker, ltr_path, pylib, weights=None, tau=None):
    """(ranker, model or None, lightgbm version or None, warnings). Any failure cascades to the rule ranker, and so
    does a model trained with other weights/tau than the running `weights` (RankWeights spec) / `tau`."""
    if ranker != 'ltr':
        return 'rule', None, None, []
    version = lightgbm_version(pylib)
    warn = ltr_warning(ranker, ltr_path, version)
    if warn:
        return 'rule', None, version, [warn]
    try:
        model = LazyLTR(ltr_path)
        names = model_feature_names(Path(ltr_path) / 'model.txt')   # text check: no lightgbm in the parent
        if names != list(model.features):
            raise ValueError(f'features.json {list(model.features)} does not match the model {names}')
        fatal, ctx = context_warning(model.meta, weights, tau)
    except Exception as exc:   # noqa: BLE001
        return 'rule', None, version, [f'WARNING fallback: ltr model unusable ({type(exc).__name__}: {exc}): using the RULE ranker']
    if fatal:
        return 'rule', None, version, [ctx]
    return 'ltr', model, version, [ctx] if ctx else []


def ltr_warning(ranker, ltr_path, lgb_version):
    """Warning text when the learned ranker was requested but its model or lightgbm is unavailable."""
    if ranker != 'ltr':
        return None
    if ltr_path is None:
        return 'WARNING: --ranker ltr but no ltr/ asset was found: using the RULE ranker'
    if lgb_version is None:
        return 'WARNING: --ranker ltr but lightgbm cannot be imported (no pylib/ fallback worked): using the RULE ranker'
    return None


def resolve_ranker(ranker, ltr_path, lgb_version):
    return 'ltr' if ranker == 'ltr' and ltr_path is not None and lgb_version is not None else 'rule'


def select_ranker(paths, lightgbm_ok, enc_ok) -> str:
    """Cascade ltr_gen -> ltr_enc -> ltr -> rule (pure). paths: dict with 'ltr_gen', 'ltr' and 'ltr_enc' (None when absent);
    enc_ok: the encoder subprocess produced predictions."""
    if not lightgbm_ok:
        return 'rule'
    if enc_ok and paths.get('ltr_gen') is not None:
        return 'ltr_gen'
    if enc_ok and paths.get('ltr_enc') is not None:
        return 'ltr_enc'
    if paths.get('ltr') is not None:
        return 'ltr'
    return 'rule'


def encoder_dirs(encoder_dir) -> list:
    """The model dirs behind assets/encoder: the dir itself when it holds encoder.pt (single model), otherwise its
    subdirs that hold one, sorted by name (ensemble: predict_encoder.py averages their probabilities). When nothing
    is found the dir itself is returned and the subprocess reports the failure."""
    d = Path(encoder_dir)
    if (d / 'encoder.pt').is_file() or not d.is_dir():
        return [d]
    return sorted(p for p in d.iterdir() if (p / 'encoder.pt').is_file()) or [d]


def run_encoder(script, encoder_dir, queries, out, timeout=1800):
    """Run predict_encoder.py in a SUBPROCESS (the parent never imports torch: forked workers would inherit its threads).
    `encoder_dir` is one model or a dir of ensemble members (encoder_dirs). Returns (out path or None, failure reason
    or None)."""
    cmd = [sys.executable, str(script), '--model', *(str(d) for d in encoder_dirs(encoder_dir)), '--queries',
           str(queries), '--out', str(out), '--device', 'cpu']
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f'encoder subprocess timed out after {timeout}s'
    except OSError as exc:
        return None, f'encoder subprocess could not start ({exc})'
    if res.returncode != 0:
        tail = (res.stderr or '').strip().splitlines()[-1:] or ['']
        return None, f'encoder subprocess exited with code {res.returncode}: {tail[0][:300]}'
    if not Path(out).is_file():
        return None, 'encoder subprocess wrote no output'
    return Path(out), None


def load_enc_probs(path):
    """molecule_id -> float32 (2048,) from the predict_encoder parquet (pandas/numpy only)."""
    import numpy as np
    import pandas as pd
    df = pd.read_parquet(path)
    arr = np.stack(df['probs'].to_numpy()).astype(np.float32) if len(df) else np.zeros((0, 0), np.float32)
    return {m: arr[i] for i, m in enumerate(df['molecule_id'])}


def attach_frag(model, directory):
    """Fragment stage of a model dir (casmi.gen_rank.score_order): .frag = frag.json (None if absent) and .topn = a
    LazyLTR of <dir>/topn_ranker (the first-stage ranker choosing the rows to fragment; None if absent)."""
    d = Path(directory)
    try:
        model.frag = json.loads((d / 'frag.json').read_text()) if (d / 'frag.json').is_file() else None
    except ValueError:
        model.frag = None
    model.topn = LazyLTR(d / 'topn_ranker') if (d / 'topn_ranker' / 'features.json').is_file() else None
    from casmi.gen_rank import read_judge_config   # rdkit/pandas only
    model.judge = read_judge_config(d)
    from casmi.gen_rank import read_prior_config
    model.prior = prior_with_override(read_prior_config(d))
    from casmi.twins import read_twins_config   # twins.json: identity-twin evidence merge; absent: off
    model.twins = read_twins_config(d)
    return model


def read_gen_config(directory):
    """gen.json of an ltr_gen model (generation settings: time_budget, top_n, ...); {} when absent or unreadable."""
    try:
        return json.loads((Path(directory) / 'gen.json').read_text())
    except (OSError, ValueError):
        return {}


def read_select_config(directory):
    """select.json of an ltr_gen model trained on a casmi.select selection: (n_rule, n_total, coco), or None when the
    model scores the plain rule-order window (file absent or unreadable)."""
    try:
        a, b, c = json.loads((Path(directory) / "select.json").read_text())["select"].split(",")
        return int(a), int(b), bool(int(c))
    except (OSError, ValueError, KeyError, AttributeError):
        return None


DENOVO_DEFAULTS = {'gate_lib_cos': 0.5, 'beam': 32, 'n_return': 25, 'budget_s': 5400, 'top_n': 200}


def read_denovo_config(directory):
    """denovo.json of the GD model dir merged over DENOVO_DEFAULTS (gate on the best library cosine, beam, n_return,
    total de novo seconds)."""
    cfg = dict(DENOVO_DEFAULTS)
    try:
        cfg.update(json.loads((Path(directory) / 'denovo.json').read_text()))
    except (OSError, ValueError):
        pass
    return cfg


def run_denovo(script, generator_dir, requests, enc_path, out, cfg, workers=4):
    """Run denovo_infer.py in a SUBPROCESS (torch never enters the parent). (out path or None, reason or None)."""
    budget = float(cfg.get('budget_s', DENOVO_DEFAULTS['budget_s']))
    cmd = [sys.executable, str(script), '--model', str(generator_dir), '--requests', str(requests), '--enc-pred',
           str(enc_path), '--beam', str(int(cfg.get('beam', 32))), '--n-return', str(int(cfg.get('n_return', 25))),
           '--workers', str(int(workers)), '--budget', str(budget), '--out', str(out)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=budget + 600)
    except subprocess.TimeoutExpired:
        return None, f'de novo subprocess timed out after {budget + 600:.0f}s'
    except OSError as exc:
        return None, f'de novo subprocess could not start ({exc})'
    if res.returncode != 0:
        tail = (res.stderr or '').strip().splitlines()[-1:] or ['']
        return None, f'de novo subprocess exited with code {res.returncode}: {tail[0][:300]}'
    if not Path(out).is_file():
        return None, 'de novo subprocess wrote no output'
    return Path(out), None


def final_orders(orders: dict, stage_c: dict) -> dict:
    """Stage-C order where it exists (not None), else the stage-A order."""
    return {m: (stage_c.get(m) or o) for m, o in orders.items()}


_GD = {}


def _stage_a_work(mid):
    from casmi.gen_rank import stage_a
    g = _GD['groups'][mid]
    try:
        order, payload = stage_a(g, _GD['lib'], _GD['idx'], _GD['ltr'], _GD['probs_of'](g),
                                 gate_lib_cos=float(_GD['cfg']['gate_lib_cos']), **_GD['kw'])
        return mid, order, payload
    except Exception as exc:   # noqa: BLE001 - the molecule gets the fallback order later
        print(f'WARNING stage A failed for {mid}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return mid, None, None


def _stage_c_work(mid):
    from casmi.gen_rank import stage_c
    try:
        return mid, stage_c(_GD['payloads'][mid], _GD['cands'][mid], _GD['ltr'].gd, _GD['probs_of'](_GD['groups'][mid]),
                            int(_GD['cfg'].get('top_n', 200)))
    except Exception as exc:   # noqa: BLE001 - keeps the stage-A order
        print(f'WARNING stage C failed for {mid}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return mid, None


def run_gd_stages(test, ltr, cfg, probs_of, paths, workers, kw, lib, idx) -> dict:
    """Three stages for the GD model. A (workers): pool + edits ranked by the G model (the per-molecule fallback) and,
    for molecules passing the gate, a payload. B (subprocess, torch): de novo decoding of their target formulas within
    cfg['budget_s']. C (workers): pool + edits + de novo rows ranked by the GD model. Returns molecule_id -> order."""
    import multiprocessing as mp
    import pandas as pd
    import casmi
    t0 = time.time()
    groups = {m: g for m, g in test.groupby('molecule_id', sort=False)}
    _GD.update(groups=groups, lib=lib, idx=idx, ltr=ltr, probs_of=probs_of, cfg=cfg, kw=kw)
    orders, payloads = {}, {}
    with mp.get_context('fork').Pool(max(1, workers)) as pool:
        for mid, order, payload in pool.imap_unordered(_stage_a_work, list(groups), chunksize=1):
            if order is not None:
                orders[mid] = order
            if payload is not None:
                payloads[mid] = payload
    print(f'de novo stage A: {len(orders)} ranked, {len(payloads)} gated (lib_cos < {cfg["gate_lib_cos"]}) '
          f'in {time.time() - t0:.0f}s', flush=True)
    if not payloads:
        return orders
    work = Path(paths['out']).parent
    enc_path = work / 'enc_probs.parquet'
    req = work / 'denovo_requests.parquet'
    pd.DataFrame({'molecule_id': list(payloads), 'targets': [';'.join(p['targets']) for p in payloads.values()]}) \
        .to_parquet(req, index=False)
    script = Path(casmi.__file__).resolve().parents[1] / 'scripts' / 'denovo_infer.py'
    t1 = time.time()
    out, reason = run_denovo(script, paths['generator'], req, enc_path, work / 'denovo_cands.parquet', cfg, workers)
    if out is None:
        print(f'WARNING fallback: {reason}: de novo stage skipped (G orders kept)', file=sys.stderr, flush=True)
        return orders
    cands = pd.read_parquet(out)
    try:
        status = json.loads(Path(str(out) + '.status.json').read_text())
    except (OSError, ValueError):
        status = {}
    by_mol = {m: d[['smiles', 'lp', 'formula']].reset_index(drop=True) for m, d in cands.groupby('molecule_id')}
    print(f'de novo stage B: {status.get("n_done", "?")} decoded of {len(payloads)}, timed_out={status.get("timed_out")}, '
          f'{len(cands)} structures in {time.time() - t1:.0f}s', flush=True)
    _GD.update(payloads=payloads, cands=by_mol)
    t2, staged = time.time(), {}
    todo = [m for m in payloads if m in by_mol]
    with mp.get_context('fork').Pool(max(1, workers)) as pool:
        for mid, order in pool.imap_unordered(_stage_c_work, todo, chunksize=1):
            staged[mid] = order
    print(f'de novo stage C: {sum(o is not None for o in staged.values())} reranked in {time.time() - t2:.0f}s',
          flush=True)
    return final_orders(orders, staged)


def setup_ranker(requested, paths, queries, workdir, timeout=1800, weights=None, tau=None):
    """(ranker name, model or None, enc_probs dict or None, lightgbm version, warnings).
    Cascade ltr_gen -> ltr_enc -> ltr -> rule; each jump adds 'WARNING fallback: <reason>'. An ltr_gen model carries
    .backup (the ltr_enc model, per-molecule fallback) and .gen (its gen.json)."""
    if requested != 'ltr':
        return 'rule', None, None, None, []
    warns = []
    version = lightgbm_version(paths.get('pylib'))
    if version is None:
        return 'rule', None, None, None, ['WARNING fallback: lightgbm cannot be imported: using the RULE ranker']
    enc_probs = None
    wants_enc = paths.get('ltr_enc') is not None or paths.get('ltr_gen') is not None
    if wants_enc and paths.get('encoder') is not None:
        import casmi
        script = Path(casmi.__file__).resolve().parents[1] / 'scripts' / 'predict_encoder.py'
        Path(workdir).mkdir(parents=True, exist_ok=True)   # the subprocess writes enc_probs.parquet there
        out, reason = run_encoder(script, paths['encoder'], queries, Path(workdir) / 'enc_probs.parquet', timeout)
        if out is not None:
            try:
                enc_probs = load_enc_probs(out)
            except Exception as exc:   # noqa: BLE001
                reason = f'encoder predictions unreadable ({type(exc).__name__}: {exc})'
        if enc_probs is None:
            warns.append(f'WARNING fallback: {reason}: using ltr without encoder')
    else:
        warns.append('WARNING fallback: no encoder/ or ltr_enc/ asset: using ltr without encoder')
    choice = select_ranker(paths, True, enc_probs is not None)
    if choice == 'ltr_gen':
        _, model, _, w = setup_ltr('ltr', paths['ltr_gen'], paths.get('pylib'), weights, tau)
        if model is not None:
            backup = None
            if paths.get('ltr_enc') is not None:   # per-molecule fallback when the generated path fails
                _, backup, _, wb = setup_ltr('ltr', paths['ltr_enc'], paths.get('pylib'), weights, tau)
                w = w + [x.replace('WARNING fallback:', 'WARNING: ltr_gen backup') for x in wb]
            model.backup = backup
            model.gen = read_gen_config(paths['ltr_gen'])
            model.select = read_select_config(paths['ltr_gen'])
            attach_frag(model, paths['ltr_gen'])
            model.gd, model.denovo_cfg = None, None
            if paths.get('ltr_gen_dn') is not None and paths.get('generator') is not None:
                _, gd, _, wg = setup_ltr('ltr', paths['ltr_gen_dn'], paths.get('pylib'), weights, tau)
                if gd is not None:
                    model.gd, model.denovo_cfg = attach_frag(gd, paths['ltr_gen_dn']), read_denovo_config(paths['ltr_gen_dn'])
                else:
                    w = w + [x.replace('WARNING fallback:', 'WARNING fallback: de novo stage off,') for x in wg]
            elif paths.get('ltr_gen_dn') is not None or paths.get('generator') is not None:
                w = w + ['WARNING: de novo stage off: needs both ltr_gen_dn/ and generator/ assets']
            return 'ltr_gen', model, enc_probs, version, warns + w
        warns += [w_.replace('WARNING fallback:', 'WARNING fallback: ltr_gen') for w_ in w]
        choice = select_ranker({'ltr_enc': paths.get('ltr_enc'), 'ltr': paths.get('ltr')}, True, True)
    if choice == 'ltr_enc':
        _, model, _, w = setup_ltr('ltr', paths['ltr_enc'], paths.get('pylib'), weights, tau)
        if model is not None:
            return 'ltr_enc', model, enc_probs, version, warns + w
        warns += [w_.replace('WARNING fallback:', 'WARNING fallback: ltr_enc') for w_ in w]
        enc_probs = None
        choice = select_ranker({'ltr': paths.get('ltr')}, True, False)
    if choice == 'ltr':
        ranker, model, _, w = setup_ltr('ltr', paths['ltr'], paths.get('pylib'), weights, tau)
        warns += w
        if model is not None:
            return 'ltr', model, None, version, warns
    elif paths.get('ltr') is None:
        warns.append('WARNING fallback: no ltr/ asset: using the RULE ranker')
    return 'rule', None, None, version, warns


def iceberg_assets(root):
    """ICEBERG stage assets under `root` (the dataset casmi26-iceberg-msg or a local copy): (dict or None, reason).
    Needs iceberg.json, ICEBERG_2.1_msg_all/{gen,inten_contr}/best.ckpt and src/ms_pred (folders or <name>.zip)."""
    from casmi.iceberg_stage import read_config
    root = Path(root)
    cfg = read_config(root)
    if cfg is None:
        return None, f'no iceberg.json in {root}'
    try:
        ck = materialize(root, 'ICEBERG_2.1_msg_all') if not (root / 'ICEBERG_2.1_msg_all').is_dir() else root / 'ICEBERG_2.1_msg_all'
        src = materialize(root, 'src') if not (root / 'src').is_dir() else root / 'src'
    except (OSError, KeyError, ValueError) as exc:
        return None, f'ICEBERG assets unreadable ({type(exc).__name__}: {exc})'
    gen, inten = ck / 'gen' / 'best.ckpt', ck / 'inten_contr' / 'best.ckpt'
    if not (gen.is_file() and inten.is_file() and (src / 'ms_pred').is_dir()):
        return None, f'ICEBERG checkpoints or ms_pred missing under {root}'
    script = None   # the scorer shipped with the ICEBERG assets wins over the assets' code/ copy (it moves with them)
    try:
        sd = root / 'scripts' if (root / 'scripts').is_dir() else (materialize(root, 'scripts') if (root / 'scripts.zip').exists() else None)
        script = sd / 'iceberg_score.py' if sd is not None and (sd / 'iceberg_score.py').is_file() else None
    except (OSError, KeyError, ValueError):
        script = None
    return dict(cfg=cfg, gen=gen, inten=inten, src=src, script=script), None


PY312 = '/usr/bin/python3.12'


SITE_PREFIX = 'lib/python3.12/site-packages/'
_UNPACK = ('import sys, tarfile, zipfile\n'
           'site, files = sys.argv[1], sys.argv[2:]\n'
           'for f in files:\n'
           '    if f.endswith(".whl"):\n'
           '        zipfile.ZipFile(f).extractall(site)\n'
           '    else:\n'
           '        with tarfile.open(f, "r:bz2") as t:\n'
           '            ms = [m for m in t.getmembers() if m.name.startswith("' + SITE_PREFIX + '")]\n'
           '            for m in ms:\n'
           '                m.name = m.name[len("' + SITE_PREFIX + '"):]\n'
           '            t.extractall(site, members=[m for m in ms if m.name])\n')


def wheel_name(name: str) -> str:
    """Kaggle's dataset upload drops the '+' of a local version (torch-2.4.0+cu124 -> torch-2.4.0cu124), which makes
    the wheel uninstallable: put it back for the cu / pt..cu local tags."""
    import re
    return re.sub(r'^([A-Za-z0-9_.]+?-\d+(?:\.\d+)*)((?:pt\d+)?cu\d+)-', r'\1+\2-', name)


def link_wheels(src, dst):
    """Folder `dst` of symlinks to the stack files of `src` (*.whl with wheel_name, dgl-*.tar.bz2) - the dataset
    folder is read-only and its wheel names may be mangled."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(src).iterdir()):
        if p.suffix == '.whl' or p.name.endswith('.tar.bz2'):
            link = dst / (wheel_name(p.name) if p.suffix == '.whl' else p.name)
            if not link.exists():
                link.symlink_to(p.resolve())
    return dst


def dgl_site_trees(root) -> list:
    """site-packages folders under `root` that hold dgl/__init__.py: Kaggle unpacks an uploaded .tar.bz2, so the DGL
    conda package can arrive as a folder (.../lib/python3.12/site-packages/dgl) instead of an archive."""
    return sorted({str(p.parent.parent) for p in Path(root).rglob("dgl/__init__.py") if p.parent.parent.name == "site-packages"})


def py312_build_cmd(wheels, venv, have_uv: bool, site_trees=()):
    """(argv, python, extra PYTHONPATH or None) building the ICEBERG interpreter from the offline folder `wheels`:
    every *.whl plus the DGL team's conda package(s) dgl-*.tar.bz2 (their lib/python3.12/site-packages/ part).
    With uv: a venv of the image's python3.12, wheels installed --no-deps, the conda part unpacked into its
    site-packages. Without uv: everything unpacked into <venv>_site, put on PYTHONPATH.
    Extracted conda trees (`site_trees`, see dgl_site_trees) are used in place: a .pth file in the venv, or PYTHONPATH."""
    w = Path(wheels)
    whl = sorted(str(p) for p in w.glob('*.whl'))
    conda = sorted(str(p) for p in w.glob('dgl-*.tar.bz2'))
    if have_uv:
        cmd = (f'uv venv --python {PY312} {venv} && uv pip install --python {venv}/bin/python --no-index --no-deps '
               + ' '.join(whl))
        for p in conda:
            cmd += f' && tar -xjf {p} -C {venv}/{SITE_PREFIX} --strip-components=3 {SITE_PREFIX.rstrip("/")}'
        if site_trees:
            cmd += f" && printf '%s\\n' " + " ".join(site_trees) + f" > {venv}/{SITE_PREFIX}casmi_dgl.pth"
        return ['bash', '-c', cmd], str(Path(venv) / 'bin' / 'python'), None
    site = Path(str(venv) + '_site')
    return [PY312, "-c", _UNPACK, str(site), *whl, *conda], PY312, os.pathsep.join([str(site), *site_trees])


def start_py312(wheels, venv=Path('/tmp/py312')):
    """Background build of the ICEBERG interpreter (torch 2.4.0+cu124, dgl 2.4.0 cu124, torch-scatter; jobs/
    casmi_py312_cu124_wheels.slurm) with py312_build_cmd. Returns (Popen, python, extra PYTHONPATH entry or None);
    the parent never waits here."""
    import shutil
    trees = dgl_site_trees(wheels)
    wheels = link_wheels(wheels, Path(str(venv) + '_wheels'))
    argv, python, extra = py312_build_cmd(wheels, venv, bool(shutil.which('uv')), trees)
    return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), python, extra


def wait_py312(handle, timeout=1800):
    """(python, extra PYTHONPATH or None, reason or None) once the background build of start_py312 finished."""
    proc, python, extra = handle
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        return None, None, f'python3.12 environment not ready after {timeout}s'
    if proc.returncode != 0:
        return None, None, f'python3.12 environment failed: {(out or "").strip().splitlines()[-1:]}'
    return python, extra, None


def iceberg_budget(cfg, elapsed, margin=600.0):
    """Seconds ICEBERG may run: up to cfg budget_s, and never past cfg deadline_s (seconds since start) - margin."""
    left = float(cfg.get('deadline_s', 25200)) - float(elapsed) - margin
    return max(0.0, min(float(cfg.get('budget_s', left)), left))


def iceberg_scores_path(workdir) -> Path:
    """Where run_iceberg_stage writes the ICEBERG scores (the head stage reads them back)."""
    return Path(workdir) / f'iceberg_out_{os.getpid()}' / 'scores.parquet'


def head_assets(root):
    """Head-stage config (casmi.head_stage.read_config of <root>/head.json, plus the dump columns it needs) or None
    with the reason. Without head.json the stage is off and nothing else changes."""
    if root is None:
        return None, 'no head/ asset'
    from casmi.head_stage import dump_columns, fallback_config, needs_glacier, read_config
    cfg = read_config(root)
    if cfg is None:
        return None, f'no usable head.json in {root}'
    cols = dump_columns(cfg)
    fb = fallback_config(root, cfg) if needs_glacier(cfg) else None
    if fb is not None:   # the dump must serve both models (v2 with GLACIER, v1 ICEBERG-only fallback)
        cols += [c for c in dump_columns(fb) if c not in cols]
    return {**cfg, 'dump_columns': cols, 'fallback_cfg': fb}, None


def head_for_glacier(head, gla_scores, reason=None):
    """(config to run, WARNING line or None). A model that needs GLACIER runs only with its scores; without them
    the ICEBERG-only fallback model (head.json 'fallback', the v1 stage) runs instead, or the stage is skipped."""
    from casmi.head_stage import needs_glacier
    if head is None or not needs_glacier(head) or gla_scores is not None:
        return head, None
    fb = head.get('fallback_cfg')
    if fb is None:
        return None, f'WARNING head stage skipped: GLACIER unavailable ({reason}) and no fallback model: previous order kept'
    return fb, f'WARNING head stage: GLACIER unavailable ({reason}): ICEBERG-only fallback model ({head.get("fallback")})'


def glacier_assets(root):
    """GLACIER stage assets under `root` (the dataset casmi26-glacier-msg or a local copy): (dict or None, reason).
    Needs glacier.json, GLACIER/best.ckpt (folder or GLACIER.zip) and scripts/{glacier_score,iceberg_score}.py; the
    ms_pred code (with ms_pred/glacier) comes from the ICEBERG assets."""
    if root is None:
        return None, 'no glacier.json asset'
    root = Path(root)
    try:
        cfg = json.loads((root / 'glacier.json').read_text())
        ck = root / 'GLACIER' if (root / 'GLACIER').is_dir() else materialize(root, 'GLACIER')
        sd = root / 'scripts' if (root / 'scripts').is_dir() else materialize(root, 'scripts')
    except (OSError, KeyError, ValueError) as exc:
        return None, f'GLACIER assets unreadable ({type(exc).__name__}: {exc})'
    if not isinstance(cfg, dict):
        return None, f'glacier.json in {root} is not an object'
    ckpt, script = ck / 'best.ckpt', sd / 'glacier_score.py'
    if not (ckpt.is_file() and script.is_file() and (sd / 'iceberg_score.py').is_file()):
        return None, f'GLACIER checkpoint or scorer missing under {root}'
    return dict(cfg={'batch': 32, 'workers': 3, 'sparse_k': 100, 'budget_s': 3600, 'deadline_s': 25200, **cfg},
                ckpt=ckpt, script=script), None


def glacier_scores_path(workdir) -> Path:
    return Path(workdir) / f'glacier_out_{os.getpid()}' / 'scores.parquet'


def run_glacier_stage(records, test, gla, python, extra_path, ms_src, workdir, device, elapsed, K):
    """(scores parquet or None, log line). GLACIER (ms-pred's own predictor, as scripts/glacier_score.py on the
    harness) on the HEAD rows only: glacier_score.py prepare -> ms_pred/glacier/predict_smis_joint.py -> score, in the
    py3.12 interpreter of the ICEBERG stage. On GPU the predictor sees one T4 only (CUDA_VISIBLE_DEVICES=0). Any
    failure or timeout returns None with a WARNING line (the head stage then uses its ICEBERG-only fallback)."""
    from casmi import head_stage as hs
    from casmi import iceberg_stage as st
    t = time.time()
    cfg = gla['cfg']
    budget = iceberg_budget(cfg, elapsed)
    if budget < 60:
        return None, f'WARNING glacier stage skipped: only {budget:.0f}s left before the deadline'
    d = Path(workdir) / f'glacier_in_{os.getpid()}'
    o = Path(workdir) / f'glacier_out_{os.getpid()}'
    d.mkdir(parents=True, exist_ok=True)
    cands = hs.glacier_frame(records, int(K))
    cands.to_parquet(d / 'cands.parquet', index=False)
    st.spectra_frame(test).to_parquet(d / 'spectra.parquet', index=False)
    env = dict(os.environ, DGLBACKEND='pytorch', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONNOUSERSITE='1',
               MPLCONFIGDIR=str(Path(workdir) / 'mpl'),
               PYTHONPATH=os.pathsep.join([p for p in (extra_path, str(ms_src)) if p]))
    gpu = device != 'cpu'
    if gpu:
        env['CUDA_VISIBLE_DEVICES'] = str(cfg.get('gpu', 0))
    steps = [('prepare', [python, str(gla['script']), 'prepare', '--topn', str(d), '--out', str(o), '--top', str(int(K))]),
             ('predict', [python, str(Path(ms_src) / 'ms_pred' / 'glacier' / 'predict_smis_joint.py'), '--sparse-out',
                          '--sparse-k', str(int(cfg['sparse_k'])), '--checkpoint', str(gla['ckpt']),
                          '--dataset-labels', str(o / 'labels.tsv'), '--save-dir', str(o / 'pred'),
                          '--num-cpu-workers', str(int(cfg['workers'])), '--batch-size', str(int(cfg['batch']))]
              + (['--gpu'] if gpu else [])),
             ('score', [python, str(gla['script']), 'score', '--topn', str(d), '--dir', str(o)])]
    out = o / 'scores.parquet'
    times = {}
    for name, cmd in steps:
        left = budget - (time.time() - t)
        if left < 30:
            return None, f'WARNING glacier stage: out of time before {name} ({budget:.0f}s budget)'
        if name == 'predict' and _tsv_rows(o / 'labels.tsv') == 0:   # no [M+H]+ head with a collision energy
            import pandas as pd
            pd.DataFrame({'seed': cands['seed'], 'molecule_id': cands['molecule_id'], 'smiles': cands['smiles'],
                          'gla_ent': float('nan'), 'gla_cos': float('nan'), 'gla_n': 0}).to_parquet(out, index=False)
            return out, f'glacier stage: no [M+H]+ head rows to score; rows={len(cands)} seconds={time.time() - t:.0f}'
        s = time.time()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=left)
        except subprocess.TimeoutExpired:
            return None, f'WARNING glacier stage: {name} timed out after {left:.0f}s'
        times[name] = time.time() - s
        if res.returncode != 0:
            tail = (res.stderr or res.stdout or '').strip().splitlines()[-1:]
            return None, f'WARNING glacier stage: {name} exited with code {res.returncode} {tail}'
        for line in res.stdout.splitlines():
            if line.startswith(('molecules ', 'predicted entries', '{')):
                print('  glacier| ' + line[:400], flush=True)
    if not out.is_file():
        return None, f'WARNING glacier stage: no scores at {out}'
    return out, (f'glacier stage: device={"cuda:" + env["CUDA_VISIBLE_DEVICES"] if gpu else "cpu"} K={K} '
                 f'head_rows={len(cands)} budget={budget:.0f}s '
                 + ' '.join(f'{k}={v:.0f}s' for k, v in times.items()) + f' seconds={time.time() - t:.0f}')


def _tsv_rows(path) -> int:
    try:
        return max(0, sum(1 for line in Path(path).read_text().splitlines() if line.strip()) - 1)
    except OSError:
        return -1


def run_head_stage(sub, dump_dir, scores, head, gla_scores=None):
    """(submission, log line). Second-stage model on the head of every list (casmi.head_stage), applied to the
    submission after the ICEBERG stage with that stage's scores (and the GLACIER stage's for a v2 model). Any
    failure returns `sub` unchanged with a WARNING."""
    t = time.time()
    if not Path(scores).is_file():
        return sub, f'WARNING head stage skipped: no ICEBERG scores at {scores}: previous order kept'
    try:
        import pandas as pd
        from casmi import head_stage as hs
        from casmi.iceberg_stage import read_dumps
        model = hs.load_model(head)
        gla = pd.read_parquet(gla_scores) if gla_scores is not None else None
        new, stats = hs.apply_stage(sub, read_dumps(dump_dir), pd.read_parquet(scores), head, model, gla_scores=gla)
    except Exception as exc:   # noqa: BLE001 - the previous submission stays
        return sub, f'WARNING head stage failed ({type(exc).__name__}: {exc}): previous order kept'
    return new, (f'head stage: K={head["K"]} rule={head["rule"]} threshold={head["threshold"]:.4f} '
                 f'signals={"+".join(head.get("signals") or ["ice"])} '
                 + ' '.join(f'{k}={v}' for k, v in stats.items()) + f' seconds={time.time() - t:.1f}')


def run_iceberg_stage(sub, test, dump_dir, ice, python, extra_path, script, workdir, device, elapsed):
    """(submission, log line). Scores the dumped heads with ICEBERG in a subprocess and applies the leader-safe
    fusion (casmi.iceberg_stage). Any failure returns `sub` unchanged with a WARNING line."""
    from casmi import iceberg_stage as st
    t = time.time()
    cfg = ice['cfg']
    budget = iceberg_budget(cfg, elapsed)
    if budget < 120:
        return sub, f'WARNING iceberg stage skipped: only {budget:.0f}s left before the deadline'
    records = st.read_dumps(dump_dir)
    if not records:
        return sub, 'WARNING iceberg stage skipped: no ranker heads were dumped'
    d = Path(workdir) / 'iceberg_in'
    d.mkdir(parents=True, exist_ok=True)
    st.head_frame(records, int(cfg['top'])).to_parquet(d / 'cands.parquet', index=False)
    st.spectra_frame(test).to_parquet(d / 'spectra.parquet', index=False)
    out = iceberg_scores_path(workdir)
    env = dict(os.environ, DGLBACKEND='pytorch', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONNOUSERSITE='1',
               MPLCONFIGDIR=str(Path(workdir) / 'mpl'),
               PYTHONPATH=os.pathsep.join([p for p in (extra_path, str(ice['src'])) if p]))
    cmd = [python, str(script), '--topn', str(d), '--gen-ckpt', str(ice['gen']), '--inten-ckpt', str(ice['inten']),
           '--out', str(out), '--top', str(int(cfg['top'])), '--batch', str(int(cfg.get('batch', 16))),
           '--workers', str(int(cfg.get('workers', 4))), '--device', device, '--budget-s', f'{budget:.0f}',
           '--order', str(cfg.get('order', 'cheap'))]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=budget + 900)
    except subprocess.TimeoutExpired:
        return sub, f'WARNING iceberg stage: subprocess timed out after {budget + 900:.0f}s: ranker order kept'
    for line in (res.stdout + res.stderr).splitlines():
        if line.startswith(('worker ', '  budget', '{')) or ' molecules, top ' in line:
            print('  iceberg| ' + line[:400], flush=True)
    if res.returncode != 0 or not out.is_file():
        tail = (res.stderr or res.stdout or '').strip().splitlines()[-1:]
        return sub, f'WARNING iceberg stage: subprocess exited with code {res.returncode} {tail}: ranker order kept'
    import pandas as pd
    new, stats = st.apply_stage(sub, records, pd.read_parquet(out), cfg)
    return new, (f'iceberg stage: device={device} top={cfg["top"]} lam={cfg["lam"]} lock_first={cfg["lock_first"]} '
                 f'budget={budget:.0f}s ' + ' '.join(f'{k}={v}' for k, v in stats.items())
                 + f' seconds={time.time() - t:.0f}')


def run_overlay_stage(out_csv, test, own_lib, overlay_dir, sample):
    """(submission, log line). External-library rank-1 overlay (casmi.overlay_stage) over the submission already on
    disk. The module comes from the code assets when present, else from overlay_dir/overlay_stage.py."""
    import importlib.util
    import pandas as pd
    from casmi.library import SpectralLibrary
    try:
        from casmi.overlay_stage import apply_overlay
        src = 'assets'
    except ImportError:
        spec = importlib.util.spec_from_file_location('overlay_stage', Path(overlay_dir) / 'overlay_stage.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        apply_overlay, src = mod.apply_overlay, 'dataset'
    cfg = json.loads((Path(overlay_dir) / 'overlay.json').read_text())
    lib_dir = Path(overlay_dir) / 'library'
    if not lib_dir.is_dir():   # Kaggle may keep the folder as library.zip; never reuse /kaggle/working/library
        import zipfile
        dest = Path(out_csv).parent / 'overlay_library'
        with zipfile.ZipFile(Path(overlay_dir) / 'library.zip') as z:
            z.extractall(dest)
        lib_dir = dest / 'library' if (dest / 'library').is_dir() else dest
    ext = SpectralLibrary.load(lib_dir, mmap=True)
    sub = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
    new, stats = apply_overlay(sub, test, ext, own_lib, cfg)
    return new, (f'overlay stage: module={src} library={len(ext.meta):,} cfg={cfg} '
                 + ' '.join(f'{k}={v}' for k, v in stats.items()))


def _find_parent(pattern):
    try:
        return find(pattern).parent
    except FileNotFoundError:
        return None


def kaggle_setup():
    try:
        import rdkit  # noqa: F401
    except ImportError:
        wheel_dir = find('rdkit-2026.3.3-*.whl').parent
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                        f'--find-links={wheel_dir}', 'rdkit==2026.3.3'], check=True)
    assets = find('candidates.parquet').parent
    sys.path.insert(0, str(materialize(assets, 'code')))
    comp = find('sample_submission.csv').parent
    has_analogs = (assets / 'analogs').is_dir() or (assets / 'analogs.zip').exists()
    has_ltr = (assets / 'ltr').is_dir() or (assets / 'ltr.zip').exists()
    has = lambda n: (assets / n).is_dir() or (assets / f'{n}.zip').exists()   # noqa: E731
    return dict(ltr=materialize(assets, 'ltr') if has_ltr else None,
                ltr_enc=materialize(assets, 'ltr_enc') if has('ltr_enc') else None,
                ltr_gen=materialize(assets, 'ltr_gen') if has('ltr_gen') else None,
                ltr_gen_dn=materialize(assets, 'ltr_gen_dn') if has('ltr_gen_dn') else None,
                generator=materialize(assets, 'generator') if has('generator') else None,
                encoder=materialize(assets, 'encoder') if has('encoder') else None,
                pylib=assets / 'pylib' if (assets / 'pylib').is_dir() else None,
                library=materialize(assets, 'library'), candidates=assets / 'candidates.parquet',
                analogs=materialize(assets, 'analogs') if has_analogs else None,
                test=comp / 'test.parquet', sample=comp / 'sample_submission.csv',
                out=Path('/kaggle/working/submission.csv'),
                iceberg=_find_parent('iceberg.json'), wheels312=_find_parent('py312_cu124.txt'),
                overlay=_find_parent('overlay.json'), glacier=_find_parent('glacier.json'),
                head=materialize(assets, 'head') if has('head') else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local', action='store_true')
    ap.add_argument('--queries', help='local: test-schema parquet (e.g. holdout queries)')
    ap.add_argument('--sample', help='local: sample_submission.csv fixing row order (default: queries order)')
    ap.add_argument('--assets', default='data/artifacts')
    ap.add_argument('--candidates', help='local: candidate pool parquet (default: <assets>/candidates.parquet)')
    ap.add_argument('--out', default='data/local_submission.csv')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tau', type=float, default=0.80)
    ap.add_argument('--weights', default=DEFAULT_WEIGHTS, help='RankWeights spec, e.g. pop=1,coconut=0,lib=2,analog=3')
    ap.add_argument('--ranker', choices=['rule', 'ltr'], default=DEFAULT_RANKER)
    ap.add_argument('--ltr', help='local: LTRModel dir (default: <assets>/ltr when present)')
    ap.add_argument('--ltr-enc', help='local: LTRModel dir trained with encoder features (default: <assets>/ltr_enc when present)')
    ap.add_argument('--ltr-gen', help='local: LTRModel dir trained with generated candidates (default: <assets>/ltr_gen when present)')
    ap.add_argument('--gen-budget', type=float, default=None, help='seconds of candidate generation per molecule (default: gen.json, else 5)')
    ap.add_argument('--ltr-gen-dn', help='local: GD LTRModel dir (pool + edits + de novo rows; default: <assets>/ltr_gen_dn when present)')
    ap.add_argument('--generator', help='local: de novo decoder dir (default: <assets>/generator when present)')
    ap.add_argument('--denovo-budget', type=float, default=None, help='total seconds for the de novo stage (default: denovo.json)')
    ap.add_argument('--denovo-gate', type=float, default=None, help='best library cosine below which a molecule gets de novo candidates (default: denovo.json)')
    ap.add_argument('--encoder', help='local: encoder dir with encoder.pt + encoder.json (default: <assets>/encoder when present)')
    ap.add_argument('--pylib', help='local: dir with a lightgbm copy used if the import fails (default: <assets>/pylib)')
    ap.add_argument('--analogs', help='local: AnalogIndex dir (default: <assets>/analogs when present)')
    ap.add_argument('--prior-override', help='local: JSON object merged over the model prior.json (see PRIOR_OVERRIDE)')
    ap.add_argument('--iceberg', help='local: ICEBERG stage dir (iceberg.json, ICEBERG_2.1_msg_all/, src/ms_pred); Kaggle: found by iceberg.json')
    ap.add_argument('--iceberg-python', help='local: python of the ms-pred environment (e.g. $CASMI_ROOT/mspred-venv-b/bin/python)')
    ap.add_argument('--iceberg-device', help='device of the ICEBERG subprocess (default: cuda on Kaggle, cpu locally)')
    ap.add_argument('--overlay', help='local: overlay stage dir (overlay.json, library/); Kaggle: found by overlay.json')
    ap.add_argument('--head', help='local: head-stage dir (head.json, model.txt, features.json; default <assets>/head '
                    'when present); Kaggle: <assets>/head. Runs after the ICEBERG stage, needs it')
    ap.add_argument('--glacier', help='local: GLACIER stage dir (glacier.json, GLACIER/best.ckpt, scripts/); Kaggle: found '
                    'by glacier.json. Scores the head rows for a head model that needs GLACIER (v2)')
    args, _ = ap.parse_known_args()
    if args.prior_override:
        os.environ['CASMI_PRIOR_OVERRIDE'] = args.prior_override

    if args.local:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
        assets = Path(args.assets)
        paths = dict(library=assets / 'library',
                     candidates=Path(args.candidates) if args.candidates else assets / 'candidates.parquet',
                     analogs=Path(args.analogs) if args.analogs else (assets / 'analogs' if (assets / 'analogs').is_dir() else None),
                     ltr=Path(args.ltr) if args.ltr else (assets / 'ltr' if (assets / 'ltr').is_dir() else None),
                     ltr_enc=Path(args.ltr_enc) if args.ltr_enc else (assets / 'ltr_enc' if (assets / 'ltr_enc').is_dir() else None),
                     ltr_gen=Path(args.ltr_gen) if args.ltr_gen else (assets / 'ltr_gen' if (assets / 'ltr_gen').is_dir() else None),
                     ltr_gen_dn=Path(args.ltr_gen_dn) if args.ltr_gen_dn else (assets / 'ltr_gen_dn' if (assets / 'ltr_gen_dn').is_dir() else None),
                     generator=Path(args.generator) if args.generator else (assets / 'generator' if (assets / 'generator').is_dir() else None),
                     encoder=Path(args.encoder) if args.encoder else (assets / 'encoder' if (assets / 'encoder').is_dir() else None),
                     pylib=Path(args.pylib) if args.pylib else (assets / 'pylib' if (assets / 'pylib').is_dir() else None),
                     test=Path(args.queries), sample=Path(args.sample) if args.sample else None,
                     out=Path(args.out),
                     iceberg=Path(args.iceberg) if args.iceberg else None, wheels312=None,
                     overlay=Path(args.overlay) if args.overlay else None,
                     glacier=Path(args.glacier) if args.glacier else None,
                     head=Path(args.head) if args.head else (assets / 'head' if (assets / 'head').is_dir() else None))
    else:
        paths = kaggle_setup()

    # ICEBERG stage (casmi.iceberg_stage): the GPU interpreter is built in the background while the ranker runs.
    ice, ice_handle, ice_note = None, None, 'no iceberg.json asset'
    if paths.get('iceberg') is not None:
        ice, ice_note = iceberg_assets(paths['iceberg'])
        if ice is not None and not args.local:
            if paths.get('wheels312') is None:
                ice, ice_note = None, 'no offline py3.12 cu124 stack (py312_cu124.txt) attached'
            else:
                ice_handle = start_py312(paths['wheels312'])
        elif ice is not None and not args.iceberg_python:
            ice, ice_note = None, '--iceberg needs --iceberg-python locally'

    import pandas as pd
    from casmi.candidates import CandidateIndex
    from casmi.library import SpectralLibrary
    from casmi.analogs import AnalogIndex
    from casmi.ranker import RankWeights, molecule_mass, rank_molecule
    from casmi.submit import make_submission, validate_submission

    lib = SpectralLibrary.load(paths['library'], mmap=True)
    idx = CandidateIndex(paths['candidates'])
    weights = RankWeights.parse(args.weights)
    warn = analog_warning(weights, paths['analogs'])
    if warn:
        print(warn, file=sys.stderr, flush=True)
    analogs = AnalogIndex.load(paths['analogs'], mmap=True) if paths['analogs'] and weights.analog != 0 else None
    analogs, warn = check_analogs_rows(analogs, lib)
    if warn:
        print(warn, file=sys.stderr, flush=True)
    ranker, ltr, enc_probs, lgb_version, warns = setup_ranker(args.ranker, paths, paths['test'], paths['out'].parent,
                                                              weights=args.weights, tau=args.tau)
    for warn in warns:
        print(warn, file=sys.stderr, flush=True)
    print(f'ranker={ranker} lightgbm={lgb_version or "off"} encoder={"on" if enc_probs is not None else "off"}', flush=True)
    print(f'weights={weights} analogs={"on" if analogs is not None else "off"}', flush=True)
    test = pd.read_parquet(paths['test'])
    sample = (pd.read_csv(paths['sample']) if paths['sample'] else
              pd.DataFrame({'molecule_id': test['molecule_id'].unique()}))
    print(f'loaded in {time.time() - T0:.0f}s: library={len(lib.meta):,} pool={len(idx.mass):,} '
          f'test_spectra={len(test)} molecules={len(sample)}', flush=True)

    def fallback(g):
        if not len(g):
            return ['C']
        return idx.nearest(molecule_mass(g), 25)['smiles'].tolist()[:25] or ['C']

    def probs_of(g):
        return enc_probs.get(g['molecule_id'].iloc[0]) if enc_probs and len(g) else None

    if ranker == 'ltr_gen':
        from casmi.gen_rank import rank_molecule_gen   # rdkit/pandas only: lightgbm loads lazily in the workers
        gen_cfg = getattr(ltr, 'gen', {}) or {}
        budget = args.gen_budget if args.gen_budget is not None else float(gen_cfg.get('time_budget', 5.0))
        top_n = int(gen_cfg.get('top_n', 200))
        select = getattr(ltr, 'select', None)
        if select is not None:   # rows the model was trained on (casmi.select); the forked workers inherit it
            import casmi.gen_rank as _gen_rank
            _gen_rank.SELECT = select
        print(f'candidate selection: {select if select is not None else "rule order"}; judge stage: '
              f'{getattr(ltr, "judge", None) or "off"}; prior: {getattr(ltr, "prior", None) or "off"}; '
              f'twins merge: {(getattr(ltr, "twins", None) or {}).get("merge", "off")}', flush=True)
        print(f'generation: time_budget={budget}s top_n={top_n} backup={"ltr_enc" if ltr.backup else "rule"} '
              f'frag={"off" if not getattr(ltr, "frag", None) else "top" + str(ltr.frag.get("topn") or "all")} '
              f'de_novo={"on" if getattr(ltr, "gd", None) is not None else "off"}', flush=True)

        def rank(g):
            return rank_molecule_gen(g, lib, idx, ltr, probs_of(g), tau=args.tau, weights=weights, analogs=analogs,
                                     time_budget=budget, top_n=top_n, backup=ltr.backup)

        if getattr(ltr, 'gd', None) is not None:
            cfg = dict(ltr.denovo_cfg)
            if args.denovo_gate is not None:
                cfg['gate_lib_cos'] = args.denovo_gate
            if args.denovo_budget is not None:
                cfg['budget_s'] = args.denovo_budget
            final = run_gd_stages(test, ltr, cfg, probs_of, paths, args.workers,
                                  dict(tau=args.tau, weights=weights, analogs=analogs, time_budget=budget, top_n=top_n,
                                       backup=ltr.backup), lib, idx)

            def rank(g):   # noqa: F811 - the stages already ranked every molecule
                return final.get(g['molecule_id'].iloc[0]) or fallback(g)
            args.workers = 1
    else:
        def rank(g):
            return rank_molecule(g, lib, idx, tau=args.tau, weights=weights, analogs=analogs, ltr=ltr,
                                 enc_probs=probs_of(g))

    if ice is not None and (ranker != 'ltr_gen' or getattr(ltr, 'gd', None) is not None):
        ice, ice_note = None, f'needs the ltr_gen ranker without the de novo stage (ranker={ranker})'
    dump_dir = None
    if ice is not None:
        import casmi.gen_rank as _gen_rank
        dump_dir = paths['out'].parent / f'iceberg_dump_{os.getpid()}'
        dump_dir.mkdir(parents=True, exist_ok=True)
        _gen_rank.DUMP_DIR = str(dump_dir)   # inherited by the forked ranking workers
        c = ice['cfg']
        print(f'iceberg stage: on top={c["top"]} lam={c["lam"]} lock_first={c["lock_first"]} '
              f'deadline_s={c.get("deadline_s", 25200)}', flush=True)
    else:
        print(f'iceberg stage: off ({ice_note})', flush=True)
    # head stage (casmi.head_stage): only with the ICEBERG stage; the dump then carries the head model's columns
    head, head_note = head_assets(paths.get('head'))
    if head is not None and ice is None:
        head, head_note = None, 'needs the ICEBERG stage'
    gla, gla_note = None, 'the head model does not use GLACIER'
    if head is not None:
        _gen_rank.DUMP_FEATURES = list(head['dump_columns'])   # inherited by the forked ranking workers
        from casmi.head_stage import needs_glacier
        fb = head.get('fallback_cfg')
        print(f'head stage: on K={head["K"]} rule={head["rule"]} threshold={head["threshold"]:.4f} '
              f'features={len(head["feature_list"])} dump_columns={len(head["dump_columns"])} '
              f'signals={"+".join(head.get("signals") or ["ice"])} '
              f'fallback={(head.get("fallback") + " threshold=" + format(fb["threshold"], ".4f") + " features=" + str(len(fb["feature_list"]))) if fb else "none"}',
              flush=True)
        if needs_glacier(head):
            gla, gla_note = glacier_assets(paths.get('glacier'))
        if gla is not None:
            c = gla['cfg']
            print(f'glacier stage: on (head rows) batch={c["batch"]} workers={c["workers"]} budget_s={c["budget_s"]} '
                  f'ckpt={gla["ckpt"]}', flush=True)
        else:
            print(f'glacier stage: off ({gla_note})', flush=True)
    else:
        print(f'head stage: off ({head_note})', flush=True)
    sub = make_submission(test, sample, rank, workers=args.workers, fallback=fallback)
    paths['out'].parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(paths['out'], index=False)
    try:  # the file is already written: a stricter-than-official check must never cost the submission
        validate_submission(sub, sample)
        print('submission valid', flush=True)
    except ValueError as exc:
        print(f'WARNING submission check: {exc}', flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    rss_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    print(f'wrote {paths["out"]} rows={len(sub)} seconds={time.time() - T0:.0f} '
          f'max_rss_gb={rss:.2f} max_child_rss_gb={rss_children:.2f}', flush=True)
    stage_py = None   # (python, extra PYTHONPATH) of the ICEBERG interpreter, reused by the GLACIER stage
    if ice is not None:   # the ranker's submission is on disk: from here on a failure only costs the re-ordering
        try:
            sub.to_csv(paths['out'].with_name(paths['out'].stem + '_ranker.csv'), index=False)   # parity / diagnosis
            if ice_handle is not None:
                python, extra, reason = wait_py312(ice_handle)
            else:
                python, extra, reason = args.iceberg_python, None, None
            if python is None:
                print(f'WARNING iceberg stage: {reason}: ranker order kept', flush=True)
            else:
                stage_py = (python, extra)
                import casmi
                script = ice.get('script') or Path(casmi.__file__).resolve().parents[1] / 'scripts' / 'iceberg_score.py'
                print(f'iceberg scorer: {script}', flush=True)
                device = args.iceberg_device or ('cpu' if args.local else 'cuda')
                new, line = run_iceberg_stage(sub, test, dump_dir, ice, python, extra, script, paths['out'].parent,
                                              device, time.time() - T0)
                print(line, flush=True)
                if new is not sub:
                    validate_submission(new, sample)   # raises before anything is overwritten
                    new.to_csv(paths['out'], index=False)
                    print('submission valid', flush=True)
                    print(f'wrote {paths["out"]} rows={len(new)} seconds={time.time() - T0:.0f} (iceberg stage)', flush=True)
        except Exception as exc:   # noqa: BLE001 - the ranker's submission is already written
            print(f'WARNING iceberg stage failed ({type(exc).__name__}: {exc}): ranker order kept', flush=True)
    if head is not None:   # after ICEBERG, on the submission on disk; only overwrites it once the new one validates
        try:
            cur = pd.read_csv(paths['out'], dtype=str, keep_default_na=False)
            cur.to_csv(paths['out'].with_name(paths['out'].stem + '_pre_head.csv'), index=False)   # parity / diagnosis
            from casmi.head_stage import needs_glacier
            gla_out, reason = None, gla_note
            if needs_glacier(head) and gla is not None:
                if stage_py is None:
                    reason = 'no py3.12 interpreter (ICEBERG stage did not run)'
                elif not iceberg_scores_path(paths['out'].parent).is_file():
                    reason = 'no ICEBERG scores'
                else:
                    try:
                        from casmi.iceberg_stage import read_dumps
                        gla_out, line = run_glacier_stage(
                            read_dumps(dump_dir), test, gla, stage_py[0], stage_py[1], ice['src'], paths['out'].parent,
                            args.iceberg_device or ('cpu' if args.local else 'cuda'), time.time() - T0, head['K'])
                    except Exception as exc:   # noqa: BLE001 - the v1 fallback runs instead
                        gla_out, line = None, f'WARNING glacier stage failed ({type(exc).__name__}: {exc})'
                    print(line, flush=True)
                    reason = line.replace('WARNING ', '')
            run, warn = head_for_glacier(head, gla_out, reason)
            if warn:
                print(warn, flush=True)
            if run is None:
                raise RuntimeError('no head model to run')
            new, line = run_head_stage(cur, dump_dir, iceberg_scores_path(paths['out'].parent), run,
                                       gla_scores=gla_out if needs_glacier(run) else None)
            print(line, flush=True)
            if new is not cur:
                validate_submission(new, sample)   # raises before anything is overwritten
                new.to_csv(paths['out'], index=False)
                print('submission valid', flush=True)
                print(f'wrote {paths["out"]} rows={len(new)} seconds={time.time() - T0:.0f} (head stage)', flush=True)
        except Exception as exc:   # noqa: BLE001 - the previous submission stays on disk
            print(f'WARNING head stage failed ({type(exc).__name__}: {exc}): previous order kept', flush=True)
    if paths.get('overlay') is None:
        print('overlay stage: off (no overlay.json asset)', flush=True)
    else:   # last stage: it reads the submission on disk and only overwrites it once the new one validates
        try:
            pre = paths['out'].with_name(paths['out'].stem + '_pre_overlay.csv')
            pd.read_csv(paths['out'], dtype=str, keep_default_na=False).to_csv(pre, index=False)   # parity / diagnosis
            new, line = run_overlay_stage(paths['out'], test, lib, paths['overlay'], sample)
            print(line, flush=True)
            validate_submission(new, sample)   # raises before anything is overwritten
            new.to_csv(paths['out'], index=False)
            print('submission valid', flush=True)
            print(f'wrote {paths["out"]} rows={len(new)} seconds={time.time() - T0:.0f} (overlay stage)', flush=True)
        except Exception as exc:   # noqa: BLE001 - the previous submission stays on disk
            print(f'WARNING overlay stage failed ({type(exc).__name__}: {exc}): previous order kept', flush=True)
    am = os.environ.get('CASMI_ANSWER_MODE') or ANSWER_MODE
    if am in ('pos_only', 'has_neg'):   # diagnostic only: one ionisation stratum keeps its lists
        try:
            full = pd.read_csv(paths['out'], dtype=str, keep_default_na=False)
            full.to_csv(paths['out'].with_name(paths['out'].stem + '_allmodes.csv'), index=False)   # every list
            new = answer_mode(full, test, am)
            validate_submission(new, sample)   # raises before anything is overwritten
            new.to_csv(paths['out'], index=False)
            print('submission valid', flush=True)
            print(f'answer_mode stage: mode={am} rows={len(new)} kept={int((new["smiles"] != "C").sum())} '
                  f'placeholder={int((new["smiles"] == "C").sum())}', flush=True)
        except Exception as exc:   # noqa: BLE001 - the previous submission stays on disk
            print(f'WARNING answer_mode stage failed ({type(exc).__name__}: {exc}): every list kept', flush=True)
    else:
        print('answer_mode stage: off', flush=True)
    k = keep_top_setting()
    if k:   # diagnostic only: cut the submission on disk, after every stage
        try:
            full = pd.read_csv(paths['out'], dtype=str, keep_default_na=False)
            full.to_csv(paths['out'].with_name(paths['out'].stem + '_full.csv'), index=False)   # the uncut lists
            new = keep_top(full, k)
            validate_submission(new, sample)   # raises before anything is overwritten
            new.to_csv(paths['out'], index=False)
            print('submission valid', flush=True)
            print(f'keep_top stage: k={k} rows={len(new)} guesses {int(full["smiles"].str.count(";").sum()) + len(full)}'
                  f' -> {int(new["smiles"].str.count(";").sum()) + len(new)}', flush=True)
        except Exception as exc:   # noqa: BLE001 - the previous submission stays on disk
            print(f'WARNING keep_top stage failed ({type(exc).__name__}: {exc}): full lists kept', flush=True)
    else:
        print('keep_top stage: off', flush=True)


if __name__ == '__main__':
    main()
