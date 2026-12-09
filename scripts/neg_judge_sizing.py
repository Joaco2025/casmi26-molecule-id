"""Sizing of a negative-mode judge for the head stage (casmi.head_stage): where does the gain of the head live, and
how much would an ICEBERG-like scorer of the negative-mode molecules add? Measurement only (no training, no Kaggle).

  harness    per-molecule strata of the harness head (runs/<job>/head + the per-molecule rr parquet of
             head_stage_oof.py oof --rr-out): polarity of the query spectra (pos / neg / both) x share of the head
             rows with an ICEBERG score (none / partial / full). Per stratum and seed subset: n, weight in the v3.2
             estimator, MRR of the base (fused) list, delta of the head (and of fusion + head against the raw ranker)
             with a cluster-bootstrap CI, its contribution to the overall delta, and the oracle "pick the right
             leader among the head rows". Then the projection: a judge that does on the uncovered negative-mode
             molecules what ICEBERG does, per molecule and per class, on the covered ones.
  visible    the same composition on the visible test (test.parquet modes; head rows and ICEBERG scores of a kernel
             run's dumps).
  inventory  negative-mode spectra and structure identities on disk (train.parquet via the library meta, and the
             ingested MassBank / MoNA / GNPS / MULTIPLEX tables). NIST-derived records are already dropped at
             ingestion (casmi.extlib); NIST itself is not on disk.
  all        the three, one JSON.

  neg_judge_sizing.py all --head runs/2251097/head --rr runs/head_stage_oof/rr_v2.parquet \
      --spectra v31=runs/2248346/topn/spectra.parquet v2h=runs/2248731/topn/spectra.parquet \
      --test data/test.parquet --kernel prod=runs/2251447/kernel_output --library data/artifacts/library \
      --train data/train.parquet --ext massbank=runs/2248080/extlib/massbank.parquet ... --out X.json"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

KEYS = ['variant', 'seed', 'molecule_id']
W_V32 = {'v31:c1': 0.14, 'v2h:c2': 0.17, 'v31:c2p': 0.12, 'v31:c2q': 0.06, 'v31:c3': 0.11}
POL = ('pos', 'neg', 'both', 'none')
COV = ('none', 'partial', 'full')
SUBSETS = {'all': None, 's02': (0, 1, 2), 's34': (3, 4)}
K = 10


# ---------------------------------------------------------------- pure functions (tests/test_neg_judge_sizing.py)

def coverage_stratum(frac: float) -> str:
    """Share of a molecule's head rows with an ICEBERG score -> none / partial / full (no head rows -> none)."""
    if frac is None or not np.isfinite(frac) or frac <= 0:
        return 'none'
    return 'full' if frac >= 1.0 else 'partial'


def row_coverage(f: pd.DataFrame, n: int, col: str = 'ice') -> np.ndarray:
    """Per molecule 0..n-1: share of its head rows (f['m']) with a finite `col`; NaN without head rows."""
    ok = np.isfinite(f[col].to_numpy(float)).astype(float)
    return pd.Series(ok).groupby(f['m'].to_numpy()).mean().reindex(range(n)).to_numpy(float)


def oracle_rr(base_rr, truth_in_head) -> np.ndarray:
    """rr when the head picks the right leader: 1 if the truth is among the head rows, else the base rr."""
    return np.where(np.asarray(truth_in_head, bool), 1.0, np.asarray(base_rr, float))


def stratum_weight(cls, s, weights: dict) -> float:
    """sum_c w_c * (molecules of class c in the stratum / molecules of class c)."""
    cls, s = np.asarray(cls), np.asarray(s, bool)
    return float(sum(w * s[cls == c].mean() for c, w in weights.items() if (cls == c).any()))


def contribution(d, cls, s, weights: dict) -> float:
    """sum_c w_c * sum_{i in c and stratum} d_i / n_c: the stratum's share of the class-weighted mean delta."""
    cls, s, d = np.asarray(cls), np.asarray(s, bool), np.asarray(d, float)
    return float(sum(w * np.where(s, d, 0.0)[cls == c].mean() for c, w in weights.items() if (cls == c).any()))


class ClusterBoot:
    """Cluster bootstrap (resampled units, e.g. truth identities) of per-class sums, the same draws as
    head_rerank.Boot / casmi.lbstats.class_weighted_bootstrap. stat(x, mask) -> per-class (sum, count) for the
    point estimate and for every replicate, so any class-weighted combination gets a percentile CI."""

    def __init__(self, cls, unit, n: int = 1000, seed: int = 0):
        cls, unit = np.asarray(cls), np.asarray(unit).astype(str)
        self.classes = sorted(set(cls))
        self.cidx = np.array([self.classes.index(c) for c in cls])
        _, self.inv = np.unique(unit, return_inverse=True)
        nu = int(self.inv.max()) + 1 if len(unit) else 0
        idx = np.random.default_rng(seed).integers(0, max(nu, 1), size=(n, nu))
        self.W = np.stack([np.bincount(r, minlength=nu) for r in idx]).astype(float) if nu else np.zeros((n, 0))
        self.nu = nu

    def sums(self, x, mask=None):
        x = np.asarray(x, float)
        if mask is not None:
            x = np.where(np.asarray(mask, bool), x, 0.0)
        s = np.zeros((self.nu, len(self.classes)))
        np.add.at(s, (self.inv, self.cidx), x)
        return s.sum(0), self.W @ s   # (C,), (n, C)

    def wvec(self, weights):
        return np.array([weights.get(c, 0.0) for c in self.classes])


def _ci(point, reps) -> dict:
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    lo, hi = (np.percentile(reps, [2.5, 97.5]) if len(reps) else (np.nan, np.nan))
    return {'diff': float(point), 'lo': float(lo), 'hi': float(hi)}


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(all='ignore'):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def project_core(cb: ClusterBoot, d, src, tgt, weights: dict):
    """(point, reps) of sum_c w_c * (n_c,tgt / n_c) * (mean_c,src(d) - mean_c,tgt(d)); a class without source
    molecules takes the pooled (molecule-weighted) source mean."""
    one = np.ones(len(np.asarray(d)))
    w = cb.wvec(weights)
    n_all = cb.sums(one)
    n_src, n_tgt = cb.sums(one, src), cb.sums(one, tgt)
    s_src, s_tgt = cb.sums(d, src), cb.sums(d, tgt)
    out = []
    for k in (0, 1):
        dens = _div(s_src[k], n_src[k])
        pooled = _div(s_src[k].sum(-1), n_src[k].sum(-1))
        dens = np.where(n_src[k] > 0, dens, pooled[..., None] if np.ndim(dens) > 1 else pooled)
        own = np.where(n_tgt[k] > 0, _div(s_tgt[k], n_tgt[k]), 0.0)
        frac = _div(n_tgt[k], n_all[k])
        out.append(np.nansum(w * np.nan_to_num(frac) * (dens - own), axis=-1))
    return out[0], out[1]


def project_gain(d, cls, unit, src, tgt, weights: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    cb = ClusterBoot(cls, unit, n_boot, seed)
    p, r = project_core(cb, d, src, tgt, weights)
    out = _ci(p, r)
    return {'point': out['diff'], 'lo': out['lo'], 'hi': out['hi']}


def count_mode(df: pd.DataFrame, id_col: str, ce_col=None, mode_col: str = 'ionization_mode') -> dict:
    """Per ionization mode: spectra, distinct identities, spectra with a positive collision energy (None without a CE
    column; list-valued energies count when any is > 0), spectra with a structure identity."""
    mode = df[mode_col].astype(str).str.lower()
    out = {}
    for m in sorted(set(mode)):
        g = df[(mode == m).to_numpy()]
        ids = g[id_col]
        r = {'spectra': int(len(g)), 'identities': int(ids.dropna().nunique())}
        if ce_col is not None:
            r['spectra_with_ce'] = int(sum(_has_ce(c) for c in g[ce_col]))
        r['spectra_with_structure'] = int(ids.notna().sum())
        out[m] = r
    return out


def _has_ce(c) -> bool:
    if c is None:
        return False
    v = np.ravel(np.asarray(c, dtype=object))
    for x in v:
        try:
            x = float(x)
        except (TypeError, ValueError):
            continue
        if np.isfinite(x) and x > 0:
            return True
    return False


# ---------------------------------------------------------------- harness

def polarity_of(spectra: dict) -> dict:
    from weak_group_anatomy import mode_stratum
    out = {}
    for v, p in spectra.items():
        sp = pd.read_parquet(p, columns=['seed', 'molecule_id', 'ionization_mode'])
        for (s, mid), g in sp.groupby(['seed', 'molecule_id'], sort=False):
            out[(v, int(s), str(mid))] = mode_stratum(g['ionization_mode'])
    return out


def wmean(cb: ClusterBoot, x, mask, weights):
    """Class-weighted mean of x inside mask, renormalised to the classes present (scale of v3.2: sum w = 0.6)."""
    one = np.ones(len(np.asarray(x)))
    w = cb.wvec(weights)
    tot = w.sum()
    res = []
    for k in (0, 1):
        s, n = cb.sums(x, mask)[k], cb.sums(one, mask)[k]
        mean = _div(s, n)
        present = (n > 0) & (w > 0)
        ws = np.where(present, w, 0.0)
        res.append(_div(np.nansum(ws * np.nan_to_num(mean), axis=-1), ws.sum(-1)) * tot)
    return res


def contrib_boot(cb: ClusterBoot, d, mask, weights):
    one = np.ones(len(np.asarray(d)))
    w = cb.wvec(weights)
    res = []
    for k in (0, 1):
        res.append(np.nansum(w * _div(cb.sums(d, mask)[k], cb.sums(one)[k]), axis=-1))
    return res


def harness(a) -> dict:
    from head_rerank import KEYS as HK
    assert HK == KEYS
    d = Path(a.head)
    mol = pd.read_parquet(d / 'mol.parquet')
    mol['seed'] = mol['seed'].astype(int)
    head = pd.read_parquet(d / 'head.parquet', columns=['m', 'label', 'ice'])
    n = len(mol)
    assert head['m'].between(0, n - 1).all()
    rr = pd.read_parquet(a.rr)
    rr['seed'] = rr['seed'].astype(int)
    cols = {'base': a.col_base, 'raw': a.col_raw, 'head': a.col_head}
    miss = [c for c in cols.values() if c not in rr.columns]
    if miss:
        raise SystemExit(f'{miss} not in {a.rr}; rr columns: {[c for c in rr.columns if c.startswith("rr:")][:40]}')
    m = mol[KEYS].astype({'molecule_id': str}).merge(
        rr.astype({'molecule_id': str})[KEYS + list(cols.values())], on=KEYS, how='left', validate='one_to_one')
    assert len(m) == n and m[list(cols.values())].notna().all().all(), 'rr table does not cover the head molecules'
    r = {k: m[c].to_numpy(float) for k, c in cols.items()}
    cov = row_coverage(head, n)
    covs = np.array([coverage_stratum(x) for x in cov])
    pol_of = polarity_of(dict(x.split('=', 1) for x in a.spectra))
    pol = np.array([pol_of.get((v, int(s), str(i)), 'none') for v, s, i in mol[KEYS].itertuples(index=False)])
    in_head = pd.Series(head['label'].to_numpy() > 0).groupby(head['m'].to_numpy()).max() \
        .reindex(range(n), fill_value=False).to_numpy(bool)
    orc = oracle_rr(r['base'], in_head)
    cls = mol['cname'].to_numpy()
    unit = np.where(mol['truth'].map(lambda t: isinstance(t, str)), mol['truth'].astype(str),
                    mol[KEYS].astype(str).agg(':'.join, axis=1))
    d_head, d_chain, d_fuse = r['head'] - r['base'], r['head'] - r['raw'], r['base'] - r['raw']
    strata = {f'pol={p}': pol == p for p in POL} | {f'cov={c}': covs == c for c in COV} | \
        {f'{p}/{c}': (pol == p) & (covs == c) for p in POL for c in COV}
    strata = {k: v for k, v in strata.items() if v.any()}
    rep = {'args': {k: v for k, v in vars(a).items() if k != 'func'}, 'n': n,
           'head_row_ice_coverage': float(np.isfinite(head['ice'].to_numpy(float)).mean()),
           'molecules_with_any_ice': float((cov > 0).mean()),
           'crosstab_n': pd.crosstab(pol, covs).to_dict(), 'subsets': {}}
    tot_w = sum(W_V32.values())
    for sub, seeds in SUBSETS.items():
        keep = np.ones(n, bool) if seeds is None else mol['seed'].isin(seeds).to_numpy()
        cb = ClusterBoot(cls[keep], unit[keep], a.n_boot, 0)
        ks = {k: v[keep] for k, v in strata.items()}
        dh, dc, df_, base, oh = d_head[keep], d_chain[keep], d_fuse[keep], r['base'][keep], (orc - r['base'])[keep]
        out = {'overall': {'head_v32': _ci(*wmean(cb, dh, None, W_V32)), 'chain_v32': _ci(*wmean(cb, dc, None, W_V32)),
                           'base_mrr_v32': float(wmean(cb, base, None, W_V32)[0]),
                           'oracle_headroom_v32': float(wmean(cb, oh, None, W_V32)[0])}, 'strata': {}}
        for name, s in ks.items():
            if not s.any():
                continue
            c = cls[keep]
            e = {'n': int(s.sum()), 'n_by_class': {k: int((s & (c == k)).sum()) for k in sorted(set(c))},
                 'weight_share': stratum_weight(c, s, W_V32) / tot_w,
                 'base_mrr': float(wmean(cb, base, s, W_V32)[0]) / tot_w,
                 'head_delta': _ci(*wmean(cb, dh, s, W_V32)),
                 'head_contrib': _ci(*contrib_boot(cb, dh, s, W_V32)),
                 'fusion_delta': _ci(*wmean(cb, df_, s, W_V32)),
                 'chain_delta': _ci(*wmean(cb, dc, s, W_V32)),
                 'chain_contrib': _ci(*contrib_boot(cb, dc, s, W_V32)),
                 'oracle_headroom': float(wmean(cb, oh, s, W_V32)[0]),
                 'truth_in_head': float(in_head[keep][s].mean()),
                 'oracle_contrib': float(contribution(oh, c, s, W_V32))}
            e['head_capture_of_oracle'] = e['head_delta']['diff'] / e['oracle_headroom'] if e['oracle_headroom'] else None
            out['strata'][name] = e
        # projection: source = molecules with ICEBERG on some head row (and with positive spectra), target = no
        # ICEBERG on any head row and negative spectra; also source = full coverage only
        pk, ck = pol[keep], covs[keep]
        tgt = (ck == 'none') & np.isin(pk, ['neg', 'both'])
        srcs = {'any_cov': (ck != 'none') & np.isin(pk, ['pos', 'both']), 'full_cov': (ck == 'full') & np.isin(pk, ['pos', 'both'])}
        proj = {'target_weight_share': stratum_weight(cls[keep], tgt, W_V32) / tot_w, 'target_n': int(tgt.sum())}
        for sn, src in srcs.items():
            for dn, dd in (('head', dh), ('chain', dc)):
                proj[f'{dn}|{sn}'] = _ci(*project_core(cb, dd, src, tgt, W_V32))
        # per-class source density and target fraction, to read the projection
        proj['by_class'] = {}
        for k in sorted(set(cls[keep])):
            ck_ = cls[keep] == k
            proj['by_class'][k] = {'w': W_V32.get(k, 0.0), 'target_frac': float(tgt[ck_].mean()),
                                   'src_any_head': float(dh[ck_ & srcs['any_cov']].mean()) if (ck_ & srcs['any_cov']).any() else None,
                                   'tgt_head': float(dh[ck_ & tgt].mean()) if (ck_ & tgt).any() else None,
                                   'src_any_chain': float(dc[ck_ & srcs['any_cov']].mean()) if (ck_ & srcs['any_cov']).any() else None,
                                   'tgt_chain': float(dc[ck_ & tgt].mean()) if (ck_ & tgt).any() else None}
        out['projection'] = proj
        rep['subsets'][sub] = out
        print(f'[{sub}] head {out["overall"]["head_v32"]} target share {proj["target_weight_share"]:.3f} '
              f'proj head|any {proj["head|any_cov"]} chain|any {proj["chain|any_cov"]}', flush=True)
    return rep


# ---------------------------------------------------------------- visible

def visible(a) -> dict:
    from weak_group_anatomy import mode_stratum
    from casmi import head_stage as hs
    from casmi.iceberg_stage import read_dumps
    t = pd.read_parquet(a.test, columns=['molecule_id', 'ionization_mode'])
    pol = {str(k): mode_stratum(g['ionization_mode']) for k, g in t.groupby('molecule_id', sort=False)}
    rep = {'molecules': len(pol), 'polarity': pd.Series(pol).value_counts().to_dict(), 'kernels': {}}
    for spec in a.kernel:
        name, _, kdir = spec.partition('=')
        kdir = Path(kdir)
        dumps = sorted(kdir.glob('iceberg_dump_*'))
        outs = sorted(kdir.glob('iceberg_out_*/scores.parquet'))
        recs = read_dumps(dumps[0])
        ice = hs._scores_of(pd.read_parquet(outs[0]), 'ice_ent')
        rows, prefixed, nofeat = {}, 0, 0
        for r in recs:
            mid = str(r['molecule_id'])
            if r.get('first'):
                prefixed += 1
                continue
            if not r.get('feat'):
                nofeat += 1
                continue
            h = hs.head_rows(r, ice.get(mid, {}), K)
            rows[mid] = float(np.isfinite(h['ice'].to_numpy(float)).mean()) if len(h) else np.nan
        cov = {mid: coverage_stratum(rows.get(mid, np.nan)) for mid in pol}
        status = {mid: ('prefixed_or_no_head' if mid not in rows else cov[mid]) for mid in pol}
        tab = pd.crosstab(pd.Series(pol), pd.Series(status)).to_dict()
        rep['kernels'][name] = {'dir': str(kdir), 'dump': str(dumps[0]), 'scores': str(outs[0]), 'records': len(recs),
                                'prefixed': prefixed, 'no_features': nofeat, 'with_ice': int(sum(v > 0 for v in rows.values())),
                                'head_row_coverage': float(np.nanmean(list(rows.values()))) if rows else None,
                                'crosstab_n': tab,
                                'target_share': float(np.mean([status[m] == 'none' and pol[m] in ('neg', 'both')
                                                               for m in pol]))}
        print(f'visible {name}: {json.dumps(rep["kernels"][name])}', flush=True)
    return rep


# ---------------------------------------------------------------- inventory

def _ident_map(smiles: list, workers: int) -> dict:
    from casmi.metric import identity
    with Pool(workers) as p:
        return dict(zip(smiles, p.map(identity, smiles, chunksize=500)))


def inventory(a) -> dict:
    import pyarrow.parquet as pq
    rep = {'sources': {}}
    meta = pd.read_parquet(Path(a.library) / 'meta.parquet', columns=['mode', 'ik', 'adduct', 'ingest_lib'])
    meta = meta.rename(columns={'mode': 'ionization_mode'})
    tr = {'all': count_mode(meta, 'ik'), 'by_lib_negative': {}, 'negative_adducts': {}}
    neg = meta[meta['ionization_mode'].astype(str).str.lower() == 'negative']
    for lib, g in neg.groupby('ingest_lib'):
        tr['by_lib_negative'][str(lib)] = {'spectra': int(len(g)), 'identities': int(g['ik'].nunique())}
    tr['negative_adducts'] = neg['adduct'].value_counts().head(10).astype(int).to_dict()
    # collision energies straight from train.parquet (the library meta does not keep them)
    names = pq.read_schema(a.train).names
    ce_cols = [c for c in names if 'collision' in c.lower()]
    if ce_cols and 'ionization_mode' in names:
        t = pd.read_parquet(a.train, columns=['ionization_mode', ce_cols[0]])
        t['_id'] = 0
        cm = count_mode(t, '_id', ce_cols[0])
        tr['train_parquet_ce'] = {'column': ce_cols[0], **{k: {'spectra': v['spectra'], 'spectra_with_ce': v['spectra_with_ce']}
                                                            for k, v in cm.items()}}
    rep['sources']['train(library)'] = tr
    train_neg_ids, train_ids = set(neg['ik'].dropna()), set(meta['ik'].dropna())
    union = set()
    for spec in a.ext:
        name, _, p = spec.partition('=')
        df = pd.read_parquet(p, columns=['ionization_mode', 'normalized_smiles', 'adduct', 'ingest_lib'])
        nm = df[df['ionization_mode'].astype(str).str.lower() == 'negative'].copy()
        ids = _ident_map(nm['normalized_smiles'].dropna().unique().tolist(), a.workers)
        nm['ik'] = nm['normalized_smiles'].map(ids)
        s = set(nm['ik'].dropna())
        union |= s
        pos_n = int((df['ionization_mode'].astype(str).str.lower() == 'positive').sum())
        rep['sources'][name] = {'file': p, 'spectra_all': int(len(df)), 'spectra_positive': pos_n,
                                'negative': count_mode(nm, 'ik')['negative'] if len(nm) else {'spectra': 0, 'identities': 0},
                                'negative_identities_not_in_train_negative': len(s - train_neg_ids),
                                'negative_identities_not_in_train': len(s - train_ids),
                                'negative_adducts': nm['adduct'].value_counts().head(8).astype(int).to_dict(),
                                'negative_by_sublib_top': nm['ingest_lib'].value_counts().head(8).astype(int).to_dict(),
                                'collision_energy': 'not kept by casmi.extlib ingestion'}
        print(f'{name}: {json.dumps(rep["sources"][name]["negative"])}', flush=True)
    rep['external_union_negative_identities'] = len(union)
    rep['external_union_not_in_train_negative'] = len(union - train_neg_ids)
    rep['train_plus_external_negative_identities'] = len(union | train_neg_ids)
    rep['not_on_disk'] = ['MassSpecGym dataset (only the ICEBERG/GLACIER checkpoints; MassSpecGym is [M+H]+/[M+Na]+ '
                          'only)', 'NIST (forbidden)']
    return rep


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['all', 'harness', 'visible', 'inventory'])
    ap.add_argument('--head', nargs='+', default=[], help='name=head dir (mol/head parquet), one per ranker')
    ap.add_argument('--rr', nargs='+', default=[], help='name=per-molecule rr parquet, same names as --head')
    ap.add_argument('--col-base', default='rr:fused')
    ap.add_argument('--col-raw', default='rr:raw')
    ap.add_argument('--col-head', default='rr:ice_only|reorder_r0.020')
    ap.add_argument('--spectra', nargs='+', default=[])
    ap.add_argument('--test', default='data/test.parquet')
    ap.add_argument('--kernel', nargs='*', default=[], help='name=kernel_output dir')
    ap.add_argument('--library', default='data/artifacts/library')
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--ext', nargs='*', default=[])
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists; refusing to overwrite')
    t0 = time.time()
    rep = {'command': ' '.join(sys.argv)}
    if a.cmd in ('all', 'harness'):
        heads, rrs = dict(x.split('=', 1) for x in a.head), dict(x.split('=', 1) for x in a.rr)
        rep['harness'] = {}
        for name, h in heads.items():
            ns = argparse.Namespace(**{**vars(a), 'head': h, 'rr': rrs[name]})
            rep['harness'][name] = harness(ns)
            print(f'harness {name} done ({time.time() - t0:.0f} s)', flush=True)
    if a.cmd in ('all', 'visible'):
        rep['visible'] = visible(a)
    if a.cmd in ('all', 'inventory'):
        rep['inventory'] = inventory(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(f'-> {out} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
