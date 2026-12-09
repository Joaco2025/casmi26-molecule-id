import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location('casmi_verify_candidate',
                                               Path(__file__).resolve().parents[1] / 'scripts/verify_candidate.py')
vc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vc)

INFER_LOG = """job=2249062 nodo=amdcpu-hpc-06 inicio=2026-11-25T14:23:38-07:00 commit=34913f3 ltr_gen=data/artifacts/m1
ranker=ltr_gen lightgbm=4.7.0 encoder=on
candidate selection: (500, 800, True); judge stage: off; prior: {'prefix': 'none'}
generation: time_budget=5.0s top_n=200 backup=ltr_enc frag=top100 de_novo=off
submission valid
wrote /x/submission_test.csv rows=400 seconds=597 max_rss_gb=2.70 max_child_rss_gb=5.27
fin=2026-11-25T14:33:35-07:00
"""

TESTS_LOG = """job=2249064 nodo=amdcpu-hpc-07 inicio=2026-11-25T14:23:38-07:00 commit=34913f3
........................................................................ [ 14%]
482 passed, 8 warnings in 34.64s
fin=2026-11-25T14:24:16-07:00
"""

KERNEL_LOG = ('[{"stream_name":"stderr","time":88.2,"data":"WARNING: ltr model has no recorded weights/tau (trained '
              'before they were saved): assuming it matches the running weights\\n"}\n'
              ',{"stream_name":"stdout","time":90.0,"data":"ranker=ltr_gen lightgbm=4.6.0 encoder=on\\n"}\n'
              ',{"stream_name":"stdout","time":91.0,"data":"prior: {\'prefix\': \'none\'}\\n"}\n'
              ',{"stream_name":"stdout","time":2290.0,"data":"submission valid\\n"}\n'
              ',{"stream_name":"stdout","time":2291.0,"data":"wrote submission.csv rows=400 seconds=2287\\n"}]')

LB_LOG = """# Registro

| fecha (UTC) | ref | kernel | qué es | público | local |
|---|---|---|---|---|---|
| 2026-11-24 14:35 | 58834990 | k v10 (dataset v2026-11-24-fase3e-noprefix, job 1) | Fase 3e | **0.321** | x |
| 2026-11-25 13:21 | 58889500 | k v11 (dataset v2026-11-25-fase3f-partition, job 2) | **Diagnóstico por partición** | **0.103** | x |
| 2026-11-25 16:22 | 58898379 | k v12 (dataset v2026-11-25-fase3g-mixr500, job 3) | Fase 3g | **0.346** | x |
| 2026-11-25 (pendiente) | (pendiente) | k (dataset v2026-11-25-fase3h-mixnph, job 4) | Fase 3h | (pendiente) | x |
"""


def _delta(**by):
    return {'by_class': {k: {'cv_none_vs_ref': {'diff': d, 'lo': lo, 'hi': hi}} for k, (d, lo, hi) in by.items()}}


# ------------------------------------------------------------------ log parsers

def test_parse_infer_log_reads_validity_rows_seconds_prior_and_model():
    got = vc.parse_infer_log(INFER_LOG)
    assert got['valid'] is True and got['rows'] == 400 and got['seconds'] == 597
    assert got['prior'] == {'prefix': 'none'} and got['ltr_gen'] == 'data/artifacts/m1'
    assert got['ranker'] == 'ltr_gen' and got['commit'] == '34913f3' and got['warnings'] == []


def test_parse_infer_log_collects_warnings_and_missing_validity():
    got = vc.parse_infer_log('WARNING fallback: no ltr/ asset: using the RULE ranker\nrows=400 seconds=10\n')
    assert got['valid'] is False and got['warnings'] == ['WARNING fallback: no ltr/ asset: using the RULE ranker']


def test_parse_kernel_log_handles_kaggle_json_stream():
    got = vc.parse_infer_log(KERNEL_LOG)
    assert got['valid'] is True and got['seconds'] == 2287 and got['prior'] == {'prefix': 'none'}
    assert len(got['warnings']) == 1 and got['warnings'][0].startswith('WARNING: ltr model has no recorded')


def test_parse_tests_log_counts_passed_and_failed():
    assert vc.parse_tests_log(TESTS_LOG) == {'passed': 482, 'failed': 0, 'errors': 0, 'commit': '34913f3'}
    bad = vc.parse_tests_log('2 failed, 480 passed, 1 error in 30s\n')
    assert bad['passed'] == 480 and bad['failed'] == 2 and bad['errors'] == 1


def test_parse_lb_log_rows_scores_versions_and_diagnostics():
    rows = vc.parse_lb_log(LB_LOG)
    assert [r['score'] for r in rows] == [0.321, 0.103, 0.346, None]
    assert rows[2]['versions'] == ['v2026-11-25-fase3g-mixr500'] and rows[2]['date'] == '2026-11-25'
    assert rows[1]['diagnostic'] is True and rows[2]['diagnostic'] is False
    assert vc.best_submitted(rows)['versions'] == ['v2026-11-25-fase3g-mixr500']


# ------------------------------------------------------------------ individual checks

def test_tree_diff_lists_changed_missing_and_extra_files(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    for root in (a, b):
        (root / 'sub').mkdir(parents=True)
        (root / 'same.txt').write_text('x')
    (a / 'sub' / 'changed.py').write_text('1')
    (b / 'sub' / 'changed.py').write_text('2')
    (a / 'only_a.py').write_text('a')
    (b / 'only_b.py').write_text('b')
    (a / '__pycache__').mkdir()
    (a / '__pycache__' / 'x.pyc').write_text('ignored')
    assert vc.tree_diff(a, b) == {'changed': ['sub/changed.py'], 'only_a': ['only_a.py'], 'only_b': ['only_b.py']}


def test_delta_rule_needs_one_harness_class_with_positive_lower_bound():
    harness = ['v31:c2p', 'v31:c3']
    guard = ['v2h:c1', 'v2h:c2']
    ok = _delta(**{'v31:c2p': (0.06, 0.04, 0.08), 'v31:c3': (0.0, -0.01, 0.01),
                   'v2h:c1': (-0.005, -0.017, 0.005), 'v2h:c2': (0.003, -0.008, 0.014), 'nph:c2': (0.06, 0.04, 0.08)})
    assert vc.check_delta(ok, harness, guard, 'cv_none_vs_ref')[0] == vc.OK
    none_pos = _delta(**{'v31:c2p': (0.005, -0.004, 0.014), 'v31:c3': (0.0, -0.01, 0.01),
                         'v2h:c1': (0.0, -0.01, 0.01), 'v2h:c2': (0.0, -0.01, 0.01), 'nph:c2': (0.06, 0.04, 0.08)})
    assert vc.check_delta(none_pos, harness, guard, 'cv_none_vs_ref')[0] == vc.FAIL  # panels do not count
    worse_c1 = _delta(**{'v31:c2p': (0.06, 0.04, 0.08), 'v31:c3': (0.0, -0.01, 0.01),
                         'v2h:c1': (-0.02, -0.03, -0.01), 'v2h:c2': (0.0, -0.01, 0.01)})
    assert vc.check_delta(worse_c1, harness, guard, 'cv_none_vs_ref')[0] == vc.FAIL


def test_delta_rule_fails_when_a_class_is_missing_from_the_report():
    d = _delta(**{'v31:c2p': (0.06, 0.04, 0.08)})
    status, detail = vc.check_delta(d, ['v31:c2p'], ['v2h:c1'], 'cv_none_vs_ref')
    assert status == vc.FAIL and 'v2h:c1' in detail


def test_timing_projects_yuca_seconds_to_kaggle_and_applies_margin():
    assert vc.check_timing(597, slowdown=6.5, budget_s=32400, margin=0.8)[0] == vc.OK
    assert vc.check_timing(4500, slowdown=6.5, budget_s=32400, margin=0.8)[0] == vc.FAIL


# ------------------------------------------------------------------ end to end

def _layout(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'casmi').mkdir(parents=True)
    (repo / 'scripts').mkdir()
    (repo / 'casmi' / 'a.py').write_text('A = 1\n')
    (repo / 'scripts' / 's.py').write_text('print(1)\n')
    model = repo / 'data' / 'artifacts' / 'm1'
    (model / 'topn_ranker').mkdir(parents=True)
    (model / 'model.txt').write_text('trees')
    (model / 'prior.json').write_text('{"prefix": "none"}')
    (model / 'topn_ranker' / 'model.txt').write_text('stage1')
    assets = repo / 'kaggle' / 'assets' / 'v2026-11-25-fase3h-mixnph'
    for sub in ('casmi', 'scripts'):
        (assets / 'code' / sub).mkdir(parents=True)
    (assets / 'code' / 'casmi' / 'a.py').write_text('A = 1\n')
    (assets / 'code' / 'scripts' / 's.py').write_text('print(1)\n')
    (assets / 'ltr_gen' / 'topn_ranker').mkdir(parents=True)
    (assets / 'ltr_gen' / 'model.txt').write_text('trees')
    (assets / 'ltr_gen' / 'prior.json').write_text('{"prefix": "none"}')
    (assets / 'ltr_gen' / 'topn_ranker' / 'model.txt').write_text('stage1')
    prev = repo / 'kaggle' / 'assets' / 'v2026-11-25-fase3g-mixr500'
    (prev / 'ltr_gen').mkdir(parents=True)
    (prev / 'ltr_gen' / 'model.txt').write_text('old trees')
    logs = repo / 'logs'
    logs.mkdir()
    (logs / 'inf_1.out').write_text(INFER_LOG)
    (logs / 'inf_1.err').write_text('')
    (logs / 't_1.out').write_text(TESTS_LOG)
    (repo / 'reports').mkdir()
    (repo / 'reports' / 'lb_log.md').write_text(LB_LOG)
    delta = _delta(**{'v31:c2p': (0.06, 0.04, 0.08), 'v2h:c1': (0.0, -0.01, 0.01), 'v2h:c2': (0.0, -0.01, 0.01)})
    (repo / 'reports' / 'delta.json').write_text(json.dumps(delta))
    return repo, assets, model


def _args(repo, assets, model, *extra):
    return ['--repo', str(repo), '--assets', str(assets), '--model', str(model),
            '--infer-log', str(repo / 'logs' / 'inf_1.out'), '--tests-log', str(repo / 'logs' / 't_1.out'),
            '--delta', str(repo / 'reports' / 'delta.json'), '--delta-ref', 'v2026-11-25-fase3g-mixr500',
            '--harness-classes', 'v31:c2p', '--guard-classes', 'v2h:c1,v2h:c2', '--today', '2026-11-25', *extra]


def _by_name(checks):
    return {c['name']: c['status'] for c in checks}


def test_verify_end_to_end_ready_to_push_kernel(tmp_path):
    repo, assets, model = _layout(tmp_path)
    res = vc.verify(vc.parse_args(_args(repo, assets, model)))
    st = _by_name(res['checks'])
    assert st['tests'] == vc.OK and st['code_parity'] == vc.OK and st['model_parity'] == vc.OK
    assert st['local_inference'] == vc.OK and st['prior_parity'] == vc.OK and st['timing'] == vc.OK
    assert st['motive'] == vc.OK and st['not_repeated'] == vc.OK and st['registered'] == vc.OK
    assert st['reserve'] == vc.OK and st['kernel_log'] == vc.PENDING
    assert res['verdict'] == vc.VERDICT_PUSH


def test_verify_detects_code_drift_model_mismatch_and_wrong_reference(tmp_path):
    repo, assets, model = _layout(tmp_path)
    (repo / 'casmi' / 'a.py').write_text('A = 2\n')
    (model / 'model.txt').write_text('retrained')
    args = _args(repo, assets, model)
    args[args.index('--delta-ref') + 1] = 'v2026-11-24-fase3e-noprefix'
    res = vc.verify(vc.parse_args(args))
    st = _by_name(res['checks'])
    assert st['code_parity'] == vc.FAIL and st['model_parity'] == vc.FAIL and st['motive'] == vc.FAIL
    assert res['verdict'] == vc.VERDICT_NO


def test_verify_flags_repeated_assets_and_unregistered_candidate(tmp_path):
    repo, assets, model = _layout(tmp_path)
    prev = repo / 'kaggle' / 'assets' / 'v2026-11-25-fase3g-mixr500'
    (prev / 'ltr_gen' / 'model.txt').write_text('trees')
    (prev / 'ltr_gen' / 'prior.json').write_text('{"prefix": "none"}')
    (prev / 'ltr_gen' / 'topn_ranker').mkdir()
    (prev / 'ltr_gen' / 'topn_ranker' / 'model.txt').write_text('stage1')
    for sub in ('casmi', 'scripts'):
        (prev / 'code' / sub).mkdir(parents=True)
    (prev / 'code' / 'casmi' / 'a.py').write_text('A = 1\n')
    (prev / 'code' / 'scripts' / 's.py').write_text('print(1)\n')
    lb = repo / 'reports' / 'lb_log.md'
    lb.write_text(LB_LOG.replace('v2026-11-25-fase3h-mixnph', 'v2026-11-26-other'))
    st = _by_name(vc.verify(vc.parse_args(_args(repo, assets, model)))['checks'])
    assert st['not_repeated'] == vc.FAIL and st['registered'] == vc.FAIL


def test_verify_with_clean_kernel_log_is_ready_to_submit_and_reserve_counts_today(tmp_path):
    repo, assets, model = _layout(tmp_path)
    (repo / 'logs' / 'kernel.log').write_text(KERNEL_LOG)
    res = vc.verify(vc.parse_args(_args(repo, assets, model, '--kernel-log', str(repo / 'logs' / 'kernel.log'))))
    st = _by_name(res['checks'])
    assert st['kernel_log'] == vc.OK and res['verdict'] == vc.VERDICT_SUBMIT
    # 2 scored rows on 2026-11-25 in the log: a third Claude submission is still within the 3/5 reserve
    lb = repo / 'reports' / 'lb_log.md'
    lb.write_text(LB_LOG.replace('2026-11-24 14:35', '2026-11-25 09:00'))
    st = _by_name(vc.verify(vc.parse_args(_args(repo, assets, model)))['checks'])
    assert st['reserve'] == vc.FAIL


def test_reserve_counts_pending_rows_of_other_candidates_but_not_its_own(tmp_path):
    repo, assets, model = _layout(tmp_path)
    lb = repo / 'reports' / 'lb_log.md'
    other = '| 2026-11-25 (pendiente) | (pendiente) | k (dataset v2026-11-25-fase3x-other, job 5) | X | (pendiente) | x |\n'
    lb.write_text(LB_LOG + other)
    st = _by_name(vc.verify(vc.parse_args(_args(repo, assets, model)))['checks'])
    assert st['reserve'] == vc.FAIL  # 2 scored + 1 pending other today = 3: this one would be the 4th


def test_diagnostic_motive_allows_one_per_day(tmp_path):
    repo, assets, model = _layout(tmp_path)
    args = _args(repo, assets, model, '--diagnostic', 'si la clase 2 real se parece a c2prima')
    st = _by_name(vc.verify(vc.parse_args(args))['checks'])
    assert st['motive'] == vc.FAIL  # the 2026-11-25 diagnostic is already used
    args[args.index('--today') + 1] = '2026-11-26'
    st = _by_name(vc.verify(vc.parse_args(args))['checks'])
    assert st['motive'] == vc.OK


def test_write_report_never_overwrites(tmp_path):
    res = {'checks': [{'name': 'tests', 'status': vc.OK, 'detail': '482 passed'}], 'verdict': vc.VERDICT_PUSH,
           'meta': {'version': 'v1', 'generated': 'now'}}
    p1 = vc.write_report(res, tmp_path)
    p2 = vc.write_report(res, tmp_path)
    assert p1 != p2 and p1.exists() and p2.exists()
    assert p1.with_suffix('.json').exists()
    assert '| tests |' in p1.read_text()
