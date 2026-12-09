"""MIST 4M-aug (Zenodo 23303289, coleygroup/MIST, MIT) on the truth-vs-leader pairs of cut A
(reports/lessons/judge_hard_negatives_2026-12-01.md, scripts/judge_pairs.py). Measurement only.

  mist_pairs.py run --pairs runs/judge_pairs_s02_2251664b/pairs.parquet \
      --spectra v31=runs/2251282/topn/spectra.parquet v2h=runs/2251286/topn/spectra.parquet \
      --ckpt MISTA=data/external/mist_23303289/mist_msg_aug.ckpt MISTN=.../mist_msg_noaug.ckpt \
      --mist-src /tmp/.../MIST-<commit> --msg-cache /tmp/.../data/compact/msg --out runs/$ID/mist

Query featurizer: a port of MIST's own (src/mist/data/featurizers.py: merge_ms_spectrum + assign_subformulae +
PeakFormula.featurize) so that it runs without h5py; `run` checks parity against MIST's functions on every query
spectrum before scoring. Each spectrum row of the export is one MIST input: peaks <= precursor m/z + 1, sqrt of
max-normalised intensity, top 60 > 0.001, subformulae of the candidate's own neutral formula (20 ppm, ppm relative to
max(m/z, 200)), the 10 most intense assigned peaks + a CLS row with the formula and adduct. Negative-mode adducts are
outside MIST's ion vocabulary: those spectra are skipped (a molecule with none left gets NaN = not covered).

Candidate score = mean over the molecule's usable spectra of cos(p, b) (primary, fixed before measuring; MIST is
trained with a cosine loss) and of continuous Tanimoto sum(p b) / (sum p + sum b - sum(p b)) (informative), with p
the predicted 4096-bit Morgan probabilities and b the candidate's Morgan r2 4096 bits (no chirality, MIST's
generator). Truth and leader are each featurized with their own formula (one pass when they share it).

Integration controls (primary checkpoint): `perm` permutes the intensities among the peaks of each spectrum; `swap`
gives every molecule the spectra of another molecule (same candidate formula in the CLS row). Both must move the
predicted fingerprint and bring the truth-vs-leader share towards 0.50.

Cut (fixed beforehand): pass iff the primary share is >= 0.60 on the ICEBERG-covered pairs and >= 0.55 on the
uncovered ones (pooled v31:c2p + v2h:c2, seeds 0-2)."""
import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ELEMENTS = ['C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si']
_EIDX = {e: i for i, e in enumerate(ELEMENTS)}
ELECTRON = 0.00054858
ION_LST = ['[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+H3N+H]+', '[M]+', '[M-H4O2+H]+']
ION_MAP = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+K]+': '[M+K]+', '[M-H2O+H]+': '[M-H2O+H]+',
           '[M+NH4]+': '[M+H3N+H]+', '[M]+': '[M]+', '[M-2H2O+H]+': '[M-H4O2+H]+'}
CUT_ICE, CUT_NO_ICE = 0.60, 0.55


def _masses():
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    return np.asarray([pt.GetMostCommonIsotopeMass(e) for e in ELEMENTS], dtype=np.float64)


MONO = _masses()
_M = dict(zip(ELEMENTS, MONO))
ION_MASS = {'[M+H]+': _M['H'] - ELECTRON, '[M+Na]+': _M['Na'] - ELECTRON, '[M+K]+': _M['K'] - ELECTRON,
            '[M-H2O+H]+': -_M['O'] - _M['H'] - ELECTRON, '[M+H3N+H]+': _M['N'] + 4 * _M['H'] - ELECTRON,
            '[M]+': -ELECTRON, '[M-H4O2+H]+': -2 * _M['O'] - 3 * _M['H'] - ELECTRON}
RDBE_MULT = np.zeros(len(ELEMENTS))
for _e, _w in zip(('C', 'N', 'P', 'H', 'Cl', 'Br', 'I', 'F'), (2, 1, 1, -1, -1, -1, -1, -1)):
    RDBE_MULT[_EIDX[_e]] = _w


def formula_vec(formula: str) -> np.ndarray:
    import re
    v = np.zeros(len(ELEMENTS), dtype=np.int16)
    parts = re.findall(r'([A-Z][a-z]*)([0-9]*)', formula)
    if not parts or ''.join(a + b for a, b in parts) != formula:
        raise ValueError(f'invalid formula {formula!r}')
    for el, n in parts:
        if el not in _EIDX:
            raise ValueError(f'unsupported element {el!r}')
        v[_EIDX[el]] += 1 if n == '' else int(n)
    return v


def vec_formula(v) -> str:
    return ''.join(e if int(v[i]) == 1 else f'{e}{int(v[i])}' for i, e in enumerate(ELEMENTS) if v[i] > 0)


def mol_formula(smiles):
    """Neutral formula in MIST's element order, or None (unparsable, charged, element outside the vocabulary)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return None
    mol = Chem.AddHs(mol)
    v = np.zeros(len(ELEMENTS), dtype=np.int16)
    for a in mol.GetAtoms():
        if a.GetSymbol() not in _EIDX:
            return None
        v[_EIDX[a.GetSymbol()]] += 1
    return vec_formula(v)


def mist_ion(adduct):
    return ION_MAP.get(adduct)


def merge_peaks(mz, inten, parent_mz: float) -> np.ndarray:
    """Port of mist.data.featurizers.merge_ms_spectrum for one peak list: (n, 2) [m/z, sqrt-normalised intensity]."""
    peaks = {}
    for m, i in zip(np.asarray(mz, float).ravel(), np.asarray(inten, float).ravel()):
        if not (np.isfinite(m) and np.isfinite(i)):
            continue
        k = float(np.round(m, 4))
        if k not in peaks:
            peaks[k] = [m, i]
        else:
            peaks[k][1] = max(peaks[k][1], i)
    merged = np.asarray(list(peaks.values()), dtype=np.float64).reshape(-1, 2)
    merged = merged[(merged[:, 0] <= parent_mz + 1) & (merged[:, 1] > 0)]
    if len(merged) == 0:
        return merged
    merged[:, 1] = np.sqrt(merged[:, 1] / merged[:, 1].max())
    order = np.argsort(merged[:, 1])[::-1][:60]
    merged = merged[order]
    return merged[merged[:, 1] > 0.001]


@lru_cache(maxsize=4096)
def _heavy_space(formula: str):
    root = formula_vec(formula)
    h = _EIDX['H']
    idx = np.flatnonzero(root > 0)
    idx = idx[idx != h]
    if len(idx) == 0:
        heavy = np.zeros((1, len(root)), dtype=np.int16)
    else:
        shape = tuple(int(root[i]) + 1 for i in idx)
        counts = np.indices(shape, dtype=np.int16).reshape(len(shape), -1).T
        heavy = np.zeros((len(counts), len(root)), dtype=np.int16)
        heavy[:, idx] = counts
    hm = heavy.astype(np.float64) @ MONO
    rdbe = 1.0 + 0.5 * (heavy.astype(np.float64) @ RDBE_MULT)
    max_h = np.minimum(np.floor(2.0 * rdbe + 1e-12).astype(np.int32), int(root[h]))
    ok = max_h >= 0
    return heavy[ok], hm[ok], max_h[ok]


def assign_subformulae(mz, inten, formula: str, ion: str, ppm: float = 20.0):
    """Port of mist.data.featurizers.assign_subformulae: (forms [k, 18] int16, intensities [k]) of assigned peaks."""
    heavy, hm, max_h = _heavy_space(formula)
    h, hmass, imass = _EIDX['H'], MONO[_EIDX['H']], ION_MASS[ion]
    forms, out = [], []
    for m, i in zip(np.asarray(mz, float), np.asarray(inten, float)):
        nh = np.clip(np.floor((m - imass - hm) / hmass + 0.5).astype(np.int32), 0, max_h)
        err = np.abs(m - (hm + nh * hmass + imass))
        b = int(np.argmin(err))
        if float(err[b]) / max(float(m), 200.0) * 1e6 >= ppm:
            continue
        f = heavy[b].copy()
        f[h] = nh[b]
        forms.append(f)
        out.append(float(i))
    return np.asarray(forms, dtype=np.int16).reshape(-1, len(ELEMENTS)), np.asarray(out, dtype=np.float64)


def featurize(mz, inten, parent_mz, formula, ion, max_peaks: int = 10):
    """MIST input of one spectrum (width max_peaks + 1, CLS after the fragments) or None if the adduct or formula
    is outside MIST's vocabulary. `ion` may be one of our adduct names or a MIST ion name."""
    ion = ion if ion in ION_LST else mist_ion(ion)
    if ion is None or formula is None:
        return None
    try:
        root = formula_vec(formula)
    except ValueError:
        return None
    merged = merge_peaks(mz, inten, float(parent_mz))
    forms, its = (assign_subformulae(merged[:, 0], merged[:, 1], formula, ion) if len(merged)
                  else (np.zeros((0, len(ELEMENTS)), np.int16), np.zeros(0)))
    order = np.argsort(its)[::-1][:max_peaks]
    n, w = len(order), max_peaks + 1
    fv = np.zeros((w, len(ELEMENTS)), dtype=np.int16)
    iv = np.zeros(w, dtype=np.uint8)
    it = np.zeros(w, dtype=np.float16)       # the compact caches store intensities as float16
    pt = np.zeros(w, dtype=np.uint8)
    fv[:n], it[:n] = forms[order], its[order]
    iv[:n + 1] = ION_LST.index(ion)
    fv[n], it[n], pt[n] = root, 1.0, 3
    return {'form_vec': fv, 'ion_vec': iv, 'intens': it, 'peak_type': pt, 'length': n + 1}


def morgan4096(smiles) -> np.ndarray:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = np.zeros(4096, dtype=np.uint8)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is not None:
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), out)
    return out


def fp_scores(prob: np.ndarray, bits: np.ndarray):
    """Per row of prob [S, 4096]: cosine and continuous Tanimoto against the binary fingerprint `bits`."""
    p = np.asarray(prob, np.float64)
    b = np.asarray(bits, np.float64)
    inter = p @ b
    cos = inter / np.maximum(np.linalg.norm(p, axis=1) * np.linalg.norm(b), 1e-12)
    tani = inter / np.maximum(p.sum(1) + b.sum() - inter, 1e-12)
    return cos, tani


def perm_intensities(mz, inten, rng):
    mz, inten = np.asarray(mz, float), np.asarray(inten, float)
    return mz, inten[rng.permutation(len(inten))]


def swap_partner(keys):
    """Deterministic derangement: each molecule key gets the next one's spectra (cyclic, sorted order)."""
    ks = sorted(set(keys), key=str)
    return {k: ks[(i + 1) % len(ks)] for i, k in enumerate(ks)}


def pair_strata(pairs: pd.DataFrame, cols, key: str) -> dict:
    from judge_pairs import prefer_table
    out = {}
    for val in sorted(pairs[key].astype(str).unique()):
        sub = pairs[pairs[key].astype(str) == val].assign(cname='pooled_')
        out[val] = prefer_table(sub, cols)['pooled']
    return out


def verdict(table: dict, col: str) -> dict:
    ice, no = table['pooled']['ice'][col]['share'], table['pooled']['no_ice'][col]['share']
    ok = ice is not None and no is not None and ice >= CUT_ICE and no >= CUT_NO_ICE
    return {'col': col, 'ice': ice, 'no_ice': no, 'cut_ice': CUT_ICE, 'cut_no_ice': CUT_NO_ICE, 'pass': bool(ok)}


# ---------------------------------------------------------------- run (needs torch + the MIST source tree)

def _load_model(path, mist_src):
    import torch
    sys.path.insert(0, str(Path(mist_src) / 'src'))
    from mist.models.scaled_mist import ScaledMIST
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = ScaledMIST(**ck['config']['model'])
    model.load_state_dict(ck['ema_model'], strict=True)
    return model.eval(), {'step': int(ck.get('step', -1)), 'model': ck['config']['model'],
                          'dataset': ck['config'].get('data', {}).get('dataset_name')}


def _predict(model, feats, instr_idx, batch=256):
    import torch
    out = np.zeros((len(feats), 4096), np.float32)
    with torch.inference_mode():
        for s in range(0, len(feats), batch):
            f = feats[s:s + batch]
            b = {'form_vec': torch.from_numpy(np.stack([x['form_vec'] for x in f]).astype(np.float32)),
                 'ion_vec': torch.from_numpy(np.stack([x['ion_vec'] for x in f]).astype(np.int64)),
                 'intens': torch.from_numpy(np.stack([x['intens'] for x in f]).astype(np.float32)),
                 'types': torch.from_numpy(np.stack([x['peak_type'] for x in f]).astype(np.int64)),
                 'num_peaks': torch.tensor([x['length'] for x in f], dtype=torch.int64),
                 'instruments': torch.full((len(f),), instr_idx, dtype=torch.int64)}
            out[s:s + len(f)] = model(b)[0].float().numpy()
    return out


def _msg_sanity(model, instr_idx, cache: Path, n: int):
    """Mean cosine between predicted and true fingerprints on the first n rows of MIST's own MSG test cache."""
    part = cache / 'test' / 'part_00000'
    a = {k: np.load(part / f'{k}.npy', mmap_mode='r') for k in
         ('form_vec', 'ion_vec', 'intens', 'peak_type', 'lengths', 'fingerprints')}
    feats = [{'form_vec': a['form_vec'][i], 'ion_vec': a['ion_vec'][i], 'intens': a['intens'][i],
              'peak_type': a['peak_type'][i], 'length': int(a['lengths'][i])} for i in range(n)]
    p = _predict(model, feats, instr_idx)
    bits = np.unpackbits(np.asarray(a['fingerprints'][:n]), axis=-1, count=4096, bitorder='little')
    cos = [fp_scores(p[i:i + 1], bits[i])[0][0] for i in range(n)]
    return {'n': n, 'mean_cos_true': float(np.mean(cos)), 'width': int(a['form_vec'].shape[1])}


def _mist_parity(specs, mist_src) -> dict:
    """Compare merge_peaks/assign_subformulae with MIST's own functions on every (spectrum, formula, ion)."""
    sys.path.insert(0, str(Path(mist_src) / 'src'))
    from mist.data import featurizers as F
    n = bad = 0
    for mz, it, prec, formula, ion in specs:
        text = f'>parentmass {float(prec)!r}\n' + ''.join(f'{float(m)!r} {float(i)!r}\n' for m, i in zip(mz, it))
        ref = F.merge_ms_spectrum(text)
        mine = merge_peaks(mz, it, prec)
        same = ref.shape == mine.shape and np.allclose(ref, mine)
        if same and len(ref):
            t = F.assign_subformulae({'cand_form': formula, 'cand_ion': ion,
                                      'output_tbl': {'mz': ref[:, 0].tolist(), 'ms2_inten': ref[:, 1].tolist()}}, 20.0)
            forms, _ = assign_subformulae(ref[:, 0], ref[:, 1], formula, ion)
            rf = [] if t['output_tbl'] is None else t['output_tbl']['formula']
            same = rf == [vec_formula(f) for f in forms]
        n += 1
        bad += not same
    return {'checked': n, 'mismatches': bad}


def cmd_run(a):
    from judge_pairs import prefer_table
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite')
    t_start = time.time()
    pairs = pd.read_parquet(a.pairs)
    pairs['molecule_id'] = pairs['molecule_id'].astype(str)
    spectra = []
    for spec in a.spectra:
        v, p = spec.split('=', 1)
        s = pd.read_parquet(p).assign(variant=v)
        s['molecule_id'] = s['molecule_id'].astype(str)
        spectra.append(s)
    spectra = pd.concat(spectra, ignore_index=True)
    key = ['variant', 'seed', 'molecule_id']
    spectra = spectra.merge(pairs[key].drop_duplicates(), on=key, how='inner')
    by_mol = {k: g for k, g in spectra.groupby(key, sort=False)}
    mkeys = [tuple(r) for r in pairs[key].itertuples(index=False)]
    partner = swap_partner(mkeys)
    rng = np.random.default_rng(0)

    # one MIST input per (molecule, spectrum, candidate formula, control)
    form_of = {}
    for smi in pd.concat([pairs['truth_smiles'], pairs['leader_smiles']]).unique():
        form_of[smi] = mol_formula(smi)
    jobs, feats, parity_specs = [], [], []
    for k in mkeys:
        g = by_mol.get(k)
        p = pairs.loc[(pairs['variant'] == k[0]) & (pairs['seed'] == k[1]) & (pairs['molecule_id'] == k[2])].iloc[0]
        for formula in {form_of[p['truth_smiles']], form_of[p['leader_smiles']]} - {None}:
            for ctrl in ('orig', 'perm', 'swap'):
                src = by_mol.get(partner[k]) if ctrl == 'swap' else g
                if src is None:
                    continue
                for j, r in enumerate(src.itertuples(index=False)):
                    mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
                    if ctrl == 'perm':
                        mz, it = perm_intensities(mz, it, rng)
                    f = featurize(mz, it, r.precursor_mz, formula, r.adduct)
                    if f is None:
                        continue
                    if ctrl == 'orig':
                        parity_specs.append((mz, it, float(r.precursor_mz), formula, mist_ion(r.adduct)))
                    jobs.append({'variant': k[0], 'seed': k[1], 'molecule_id': k[2], 'formula': formula,
                                 'ctrl': ctrl, 'spec': j, 'adduct': r.adduct, 'n_frag': f['length'] - 1})
                    feats.append(f)
    jobs = pd.DataFrame(jobs)
    t_feat = time.time() - t_start
    print(f'MIST inputs {len(jobs)} ({jobs["ctrl"].value_counts().to_dict()}); featurize {t_feat:.1f}s; '
          f'mean assigned fragments (orig) {jobs.loc[jobs.ctrl == "orig", "n_frag"].mean():.2f}', flush=True)
    parity = _mist_parity(parity_specs, a.mist_src)
    print(f'parity vs MIST featurizer: {parity}', flush=True)
    if parity['mismatches']:
        raise SystemExit('featurizer differs from MIST; stopping')

    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, str(Path(a.mist_src) / 'src'))
    from mist.utils.chem_utils import get_instr_idx
    instr = get_instr_idx('timsTOF')
    bits = {s: morgan4096(s) for s in form_of}
    rep = {'args': vars(a), 'parity': parity, 'n_inputs': int(len(jobs)), 'featurize_s': t_feat, 'models': {}}
    score_cols, rows = [], {}
    orig_mask = (jobs['ctrl'] == 'orig').to_numpy()
    for name, path in (s.split('=', 1) for s in a.ckpt):
        model, info = _load_model(path, a.mist_src)
        sanity = _msg_sanity(model, instr, Path(a.msg_cache), a.sanity_n)
        sel = np.ones(len(jobs), bool) if name == a.primary else orig_mask
        t0 = time.time()
        prob = np.zeros((len(jobs), 4096), np.float32)
        prob[sel] = _predict(model, [f for f, s in zip(feats, sel) if s], instr)
        dt = time.time() - t0
        info.update(sanity=sanity, predict_s=dt, n_pred=int(sel.sum()), s_per_spectrum=dt / max(int(sel.sum()), 1))
        print(f'{name}: {info["dataset"]} step {info["step"]}; MSG test sanity {sanity}; '
              f'{sel.sum()} inputs in {dt:.1f}s ({1000 * dt / max(sel.sum(), 1):.2f} ms each)', flush=True)
        if name == a.primary:   # how much the controls move the predicted fingerprint
            o = jobs[orig_mask].reset_index().set_index(['variant', 'seed', 'molecule_id', 'formula', 'spec'])['index']
            for ctrl in ('perm', 'swap'):
                c = jobs[jobs['ctrl'] == ctrl].reset_index().set_index(
                    ['variant', 'seed', 'molecule_id', 'formula', 'spec'])['index']
                common = o.index.intersection(c.index)
                pa, pb = prob[o.loc[common].to_numpy()], prob[c.loc[common].to_numpy()]
                cs = (pa * pb).sum(1) / np.maximum(np.linalg.norm(pa, axis=1) * np.linalg.norm(pb, axis=1), 1e-12)
                info[f'fp_cos_orig_vs_{ctrl}'] = {'n': int(len(common)), 'mean': float(cs.mean()),
                                                  'median': float(np.median(cs)), 'p90': float(np.quantile(cs, .9))}
                print(f'  control {ctrl}: cos(pred orig, pred {ctrl}) mean {cs.mean():.4f} median '
                      f'{np.median(cs):.4f} (n {len(common)})', flush=True)
        rep['models'][name] = info
        ctrls = ('orig', 'perm', 'swap') if name == a.primary else ('orig',)
        for ctrl in ctrls:
            col = name if ctrl == 'orig' else f'{name}_{ctrl}'
            score_cols += [col, f'{col}_tani']
            jm = jobs['ctrl'] == ctrl
            for (v, s, mid, formula), g in jobs[jm].groupby(['variant', 'seed', 'molecule_id', 'formula']):
                P = prob[g.index.to_numpy()]
                for smi in {r for r in pairs.loc[(pairs.variant == v) & (pairs.seed == s) &
                                                 (pairs.molecule_id == mid), ['truth_smiles', 'leader_smiles']]
                            .to_numpy().ravel() if form_of[r] == formula}:
                    cos, tani = fp_scores(P, bits[smi])
                    rows.setdefault((v, s, mid, smi), {})[col] = float(cos.mean())
                    rows[(v, s, mid, smi)][f'{col}_tani'] = float(tani.mean())
    sc = pd.DataFrame([{'variant': k[0], 'seed': k[1], 'molecule_id': k[2], 'smiles': k[3], **d}
                       for k, d in rows.items()])
    for side, c in (('t', 'truth_smiles'), ('l', 'leader_smiles')):
        r = sc.rename(columns={'smiles': c, **{x: f'{x}_{side}' for x in score_cols}})
        pairs = pairs.merge(r, on=['variant', 'seed', 'molecule_id', c], how='left', validate='many_to_one')
    for x in score_cols:
        for side in 't', 'l':
            if f'{x}_{side}' not in pairs:
                pairs[f'{x}_{side}'] = np.nan
    pairs['ICE_t'], pairs['ICE_l'] = pairs['ice_t'], pairs['ice_l']
    # strata (informative): mode / adducts of the molecule's spectra, same formula, truth in MIST's MSG data
    modes = spectra.groupby(key)['ionization_mode'].agg(lambda x: '+'.join(sorted(set(x)))).rename('mode')
    adds = spectra.groupby(key)['adduct'].agg(lambda x: '+'.join(sorted(set(x)))).rename('adducts')
    pairs = pairs.merge(modes.reset_index(), on=key, how='left').merge(adds.reset_index(), on=key, how='left')
    pairs['same_formula'] = [form_of[t] == form_of[l] for t, l in zip(pairs['truth_smiles'], pairs['leader_smiles'])]
    msg_ids = set()
    for split in ('train', 'val', 'test'):
        msg_ids |= set(np.load(Path(a.msg_cache) / split / 'part_00000' / 'structure_ids.npy').astype(str))
    from rdkit import Chem
    ik = lambda s: (Chem.MolToInchiKey(Chem.MolFromSmiles(s)) or '')[:14]  # noqa: E731
    pairs['truth_in_msg'] = [ik(s) in msg_ids for s in pairs['truth_smiles']]
    pairs['leader_in_msg'] = [ik(s) in msg_ids for s in pairs['leader_smiles']]
    cols = score_cols + ['ICE']
    rep['table'] = prefer_table(pairs, cols)
    rep['strata'] = {k: pair_strata(pairs, cols, k) for k in ('mode', 'adducts', 'same_formula', 'truth_in_msg')}
    rep['verdict'] = verdict(rep['table'], a.primary)
    rep['verdict_info'] = {c: verdict(rep['table'], c) for c in score_cols}
    rep['counts'] = {'pairs': int(len(pairs)), 'same_formula': int(pairs['same_formula'].sum()),
                     'truth_in_msg': int(pairs['truth_in_msg'].sum()),
                     'leader_in_msg': int(pairs['leader_in_msg'].sum()),
                     'mode': pairs['mode'].value_counts().to_dict()}
    rep['elapsed_s'] = time.time() - t_start
    out.mkdir(parents=True)
    pairs.to_parquet(out / 'pairs_mist.parquet', index=False)
    (out / 'report.json').write_text(json.dumps(rep, indent=1, default=str))
    for name, d in rep['table'].items():
        for stratum, r in d.items():
            print(f'{name:10s} {stratum:7s} n={r["n"]:4d} ' + ' '.join(
                f'{c}={r[c]["share"]:.3f}[{r[c]["ci95"][0]:.3f},{r[c]["ci95"][1]:.3f}](n{r[c]["n_scored"]})'
                if r[c]['share'] is not None else f'{c}=-' for c in cols if not c.endswith('_tani')), flush=True)
    for k, t in rep['strata'].items():
        for val, d in t.items():
            r = d['all']
            print(f'[{k}={val}] n={r["n"]} ' + ' '.join(
                f'{c}={r[c]["share"]:.3f}(n{r[c]["n_scored"]})' if r[c]['share'] is not None else f'{c}=-'
                for c in cols if not c.endswith('_tani')), flush=True)
    print('counts', rep['counts'], flush=True)
    print('VERDICT', rep['verdict'], flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--pairs', required=True)
    r.add_argument('--spectra', nargs='+', required=True, help='variant=spectra.parquet (export_topn_v31.py)')
    r.add_argument('--ckpt', nargs='+', required=True, help='name=ckpt; the first is the primary')
    r.add_argument('--primary', default='MISTA')
    r.add_argument('--mist-src', required=True)
    r.add_argument('--msg-cache', required=True, help='data/compact/msg of msg_compact.tar.gz (sanity + overlap)')
    r.add_argument('--sanity-n', type=int, default=512)
    r.add_argument('--threads', type=int, default=8)
    r.add_argument('--out', required=True)
    a = ap.parse_args()
    cmd_run(a)


if __name__ == '__main__':
    main()
