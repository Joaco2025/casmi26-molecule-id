"""Class-3 candidate generation: formula-constrained structure edits of near structures (RDKit only, no external model).

A parent (spectral analog, top-ranked candidate, library hit) is edited by up to `max_depth` chemical edits
(methyl / hydroxyl / oxo / H2 / glycoside / acetyl attach and detach). Two edits with opposite deltas give positional
moves (methyl or OH shift, sugar move, O- vs C-methyl). Only molecules whose formula is one of `target_formulas`
survive; intermediates are pruned when the remaining formula delta cannot be closed with the edits left.

Scoring reuses the phase-2 signals: the encoder's predicted Morgan bits (soft Tanimoto, casmi.ltr.encoder_features)
and the analog score against spectral neighbours. Stereo is dropped (the metric ignores it).
"""
import re
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from casmi.metric import identity

RDLogger.DisableLog('rdApp.*')

_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')

# sugars / acyl attached through their attachment atom (index 0) to a parent O-H
HEXOSE = 'C1OC(CO)C(O)C(O)C1O'          # glucopyranosyl (stereo-free), +C6H10O5
DEOXYHEXOSE = 'C1OC(C)C(O)C(O)C1O'      # rhamnopyranosyl, +C6H10O4
PENTOSE = 'C1OCC(O)C(O)C1O'             # xylopyranosyl, +C5H8O4
ACETYL = 'C(C)=O'                       # O-acetyl, +C2H2O

_PYRANOSE = Chem.MolFromSmarts('[O;!R;X2]-[C;R1]1-[O;R1]-[C;R1]-[C;R1]-[C;R1]-[C;R1]-1')
_FURANOSE = Chem.MolFromSmarts('[O;!R;X2]-[C;R1]1-[O;R1]-[C;R1]-[C;R1]-[C;R1]-1')
_ACETATE = Chem.MolFromSmarts('[CH3]-[C;X3](=[O;X1])-[O;X2]-[#6]')


def formula_counts(formula: str):
    """'C7H8O' -> {'C': 7, 'H': 8, 'O': 1}; None for anything that is not a plain neutral formula."""
    if not isinstance(formula, str) or not formula:
        return None
    tokens = _TOKEN.findall(formula)
    if ''.join(e + n for e, n in tokens) != formula:
        return None
    out = {}
    for e, n in tokens:
        out[e] = out.get(e, 0) + (int(n) if n else 1)
    return out


def _mol_formula(mol) -> dict:
    return formula_counts(rdMolDescriptors.CalcMolFormula(mol))


def formula_of(smiles: str):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return None if mol is None else _mol_formula(mol)


def delta_key(d: dict) -> tuple:
    """Canonical hashable form of a formula delta (sorted, zeros dropped)."""
    return tuple(sorted((e, int(n)) for e, n in d.items() if n))


def _sub(a: dict, b: dict) -> tuple:
    return delta_key({e: a.get(e, 0) - b.get(e, 0) for e in set(a) | set(b)})


def formula_delta(target: str, source: str) -> tuple:
    return _sub(formula_counts(target), formula_counts(source))


def _add_keys(a: tuple, b: tuple) -> tuple:
    d = dict(a)
    for e, n in b:
        d[e] = d.get(e, 0) + n
    return delta_key(d)


# ---------------------------------------------------------------- edits (each yields edited RWMols, unsanitized)

def _has_h(atom) -> bool:
    return atom.GetTotalNumHs() > 0 and atom.GetFormalCharge() == 0


def _attach(mol, site: int, frag_smiles: str, order=Chem.BondType.SINGLE):
    frag = Chem.MolFromSmiles(frag_smiles)
    rw = Chem.RWMol(Chem.CombineMols(mol, frag))
    a = rw.GetAtomWithIdx(site)
    if a.GetNumExplicitHs() > 0:
        a.SetNumExplicitHs(a.GetNumExplicitHs() - 1)
    rw.AddBond(site, mol.GetNumAtoms(), order)
    return rw


def _remove(mol, atoms, keep_neighbours=()):
    """Delete `atoms`; heteroaromatic or bracket neighbours left behind get an explicit H per lost bond."""
    rw = Chem.RWMol(mol)
    drop = set(atoms)
    for i in drop:
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            j = nb.GetIdx()
            if j in drop:
                continue
            a = rw.GetAtomWithIdx(j)
            if a.GetNoImplicit() or (a.GetIsAromatic() and a.GetSymbol() != 'C'):
                a.SetNumExplicitHs(a.GetNumExplicitHs() + 1)
    for i in sorted(drop, reverse=True):
        rw.RemoveAtom(i)
    return rw


def _methylate(mol):
    for a in mol.GetAtoms():
        if a.GetSymbol() in ('C', 'N', 'O') and _has_h(a):
            yield _attach(mol, a.GetIdx(), 'C')


def _demethylate(mol):
    for a in mol.GetAtoms():
        if a.GetSymbol() == 'C' and a.GetDegree() == 1 and a.GetTotalNumHs() == 3:
            yield _remove(mol, [a.GetIdx()])


def _hydroxylate(mol):
    for a in mol.GetAtoms():
        if a.GetSymbol() == 'C' and _has_h(a):
            yield _attach(mol, a.GetIdx(), 'O')


def _dehydroxylate(mol):
    for a in mol.GetAtoms():
        if a.GetSymbol() == 'O' and a.GetDegree() == 1 and a.GetTotalNumHs() == 1:
            nb = a.GetNeighbors()[0]
            if nb.GetSymbol() == 'C':
                yield _remove(mol, [a.GetIdx()])


def _oxo(mol):
    """CH2 (non-aromatic) -> C=O."""
    for a in mol.GetAtoms():
        if a.GetSymbol() == 'C' and not a.GetIsAromatic() and a.GetTotalNumHs() >= 2 and a.GetDegree() >= 1:
            yield _attach(mol, a.GetIdx(), 'O', Chem.BondType.DOUBLE)


def _deoxo(mol):
    """Ketone / aldehyde C=O -> CH2 (not acids, esters or amides: the carbon has no other heteroatom)."""
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'O' or a.GetDegree() != 1 or a.GetIsAromatic():
            continue
        b = a.GetBonds()[0]
        c = a.GetNeighbors()[0]
        if b.GetBondType() == Chem.BondType.DOUBLE and c.GetSymbol() == 'C' and \
                all(n.GetSymbol() == 'C' for n in c.GetNeighbors() if n.GetIdx() != a.GetIdx()):
            yield _remove(mol, [a.GetIdx()])


def _reduce(mol):
    """Non-aromatic C=C -> C-C (+H2)."""
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic() and \
                b.GetBeginAtom().GetSymbol() == 'C' and b.GetEndAtom().GetSymbol() == 'C':
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            yield rw


def _dehydrogenate(mol):
    """sp3 C(H)-C(H) -> C=C (-H2)."""
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic() and a1.GetSymbol() == 'C' and \
                a2.GetSymbol() == 'C' and not a1.GetIsAromatic() and not a2.GetIsAromatic() and \
                a1.GetTotalNumHs() >= 1 and a2.GetTotalNumHs() >= 1 and \
                a1.GetHybridization() == Chem.HybridizationType.SP3 and \
                a2.GetHybridization() == Chem.HybridizationType.SP3:
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            yield rw


def _o_attach(frag):
    def edit(mol):
        for a in mol.GetAtoms():
            if a.GetSymbol() == 'O' and a.GetDegree() == 1 and a.GetTotalNumHs() == 1 and \
                    a.GetNeighbors()[0].GetSymbol() == 'C':
                yield _attach(mol, a.GetIdx(), frag)
    return edit


_SUGAR_SUBST = ('O', 'C')   # exocyclic substituents a terminal sugar may carry: OH, CH3, CH2OH


def _sugar_atoms(mol, match):
    """Atoms of the terminal sugar ring in `match` (linker O excluded), or None if it carries other groups."""
    ring = set(match[1:])
    atoms = set(ring)
    for i in ring:
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            j = nb.GetIdx()
            if j in ring or j == match[0]:
                continue
            if nb.GetSymbol() == 'O' and nb.GetDegree() == 1:
                atoms.add(j)
            elif nb.GetSymbol() == 'C' and nb.GetDegree() == 1:
                atoms.add(j)
            elif nb.GetSymbol() == 'C' and nb.GetDegree() == 2 and not nb.IsInRing():
                o = [x for x in nb.GetNeighbors() if x.GetIdx() != i]
                if len(o) == 1 and o[0].GetSymbol() == 'O' and o[0].GetDegree() == 1:
                    atoms |= {j, o[0].GetIdx()}
                else:
                    return None
            else:
                return None
    return atoms


def _deglycosylate(mol):
    for patt in (_PYRANOSE, _FURANOSE):
        for match in mol.GetSubstructMatches(patt, uniquify=True):
            atoms = _sugar_atoms(mol, match)
            if atoms is not None:
                yield _remove(mol, atoms)


def _deacetylate(mol):
    for match in mol.GetSubstructMatches(_ACETATE, uniquify=True):
        yield _remove(mol, match[:3])


def _d(**kw):
    return delta_key(kw)


# name -> (formula delta, edit function). Detach deltas are the negatives of the attach deltas.
EDITS = {
    'methylate': (_d(C=1, H=2), _methylate),
    'demethylate': (_d(C=-1, H=-2), _demethylate),
    'hydroxylate': (_d(O=1), _hydroxylate),
    'dehydroxylate': (_d(O=-1), _dehydroxylate),
    'oxo': (_d(O=1, H=-2), _oxo),
    'deoxo': (_d(O=-1, H=2), _deoxo),
    'reduce': (_d(H=2), _reduce),
    'dehydrogenate': (_d(H=-2), _dehydrogenate),
    'glc': (_d(C=6, H=10, O=5), _o_attach(HEXOSE)),
    'rha': (_d(C=6, H=10, O=4), _o_attach(DEOXYHEXOSE)),
    'pen': (_d(C=5, H=8, O=4), _o_attach(PENTOSE)),
    'acetyl': (_d(C=2, H=2, O=1), _o_attach(ACETYL)),
    'deacetyl': (_d(C=-2, H=-2, O=-1), _deacetylate),
}
_DEGLY = {_d(C=-6, H=-10, O=-5), _d(C=-6, H=-10, O=-4), _d(C=-5, H=-8, O=-4)}


def _edits_for(delta: tuple):
    """Edit names whose delta can equal `delta` (deglycosylation covers three sugar deltas)."""
    out = [n for n, (d, _) in EDITS.items() if d == delta]
    if delta in _DEGLY:
        out.append('deglycosylate')
    return out


_ALL_DELTAS = [d for d, _ in EDITS.values()] + sorted(_DEGLY)


def _reachable(k: int) -> set:
    """Formula deltas reachable with exactly 1..k edits."""
    out = set()
    for n in range(1, k + 1):
        for combo in combinations_with_replacement(_ALL_DELTAS, n):
            s = ()
            for d in combo:
                s = _add_keys(s, d)
            out.add(s)
    return out


_REACH = {k: _reachable(k) for k in range(1, 4)}


def _apply(mol, name):
    fn = _deglycosylate if name == 'deglycosylate' else EDITS[name][1]
    for rw in fn(mol):
        try:
            m = rw.GetMol()
            Chem.SanitizeMol(m)
            smi = Chem.MolToSmiles(m)
            m2 = Chem.MolFromSmiles(smi)
        except Exception:   # noqa: BLE001 - an impossible edit is just skipped
            continue
        if m2 is not None:
            yield smi, m2


def _clean_parent(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    return mol


def generate(parents, target_formulas, max_depth: int = 2, max_products: int = 50000,
             time_budget: float = None) -> pd.DataFrame:
    """Edited structures of `parents` whose formula is in `target_formulas`.

    Returns columns smiles (canonical, stereo-free, unique), formula, parent (index into `parents`), path
    ('edit1+edit2'). Parents themselves (canonical SMILES) are never returned. Invalid inputs are skipped;
    at most `max_products` rows are returned (parents in the given order: earlier parents first). With `time_budget`
    (seconds) no new parent or edit level is started once the budget is spent (results so far are returned)."""
    import time
    t_end = None if time_budget is None else time.monotonic() + time_budget
    targets = {}
    for f in target_formulas:
        c = formula_counts(f)
        if c is not None:
            targets[f] = c
    rows, seen = [], set()
    clean = [_clean_parent(p) for p in parents]
    seen |= {Chem.MolToSmiles(m) for m in clean if m is not None}
    if not targets:
        return pd.DataFrame(columns=['smiles', 'formula', 'parent', 'path'])
    for pi, mol in enumerate(clean):
        if t_end is not None and time.monotonic() >= t_end:
            break
        if mol is None:
            continue
        pf = _mol_formula(mol)
        if pf is None:   # charged or isotopic parent: formula not comparable
            continue
        frontier = [(mol, pf, '')]
        for depth in range(1, max_depth + 1):
            left = max_depth - depth          # edits still available after this level
            nxt = []
            for m, mf, path in frontier:
                if t_end is not None and time.monotonic() >= t_end:
                    break
                rem ={f: _sub(targets[f], mf) for f in targets}
                if left == 0:   # last level: only edits that close a target delta exactly
                    names = sorted({n for r in rem.values() for n in _edits_for(r)})
                else:
                    names = list(EDITS) + ['deglycosylate']
                for name in names:
                    for smi, m2 in _apply(m, name):
                        if smi in seen:
                            continue
                        f2 = _mol_formula(m2)
                        if f2 is None:
                            continue
                        r2 = {f: _sub(targets[f], f2) for f in targets}
                        hit = [f for f, r in r2.items() if r == ()]
                        if not hit and (left == 0 or not any(r in _REACH[left] for r in r2.values())):
                            continue
                        seen.add(smi)
                        p2 = f'{path}+{name}' if path else name
                        if hit:
                            rows.append((smi, hit[0], pi, p2))
                            if len(rows) >= max_products:
                                return pd.DataFrame(rows, columns=['smiles', 'formula', 'parent', 'path'])
                        if left > 0:
                            nxt.append((m2, f2, p2))
            frontier = nxt
            if not frontier:
                break
    return pd.DataFrame(rows, columns=['smiles', 'formula', 'parent', 'path'])


def score_candidates(smiles, enc_probs=None, neigh_smiles=None, neigh_mcos=None) -> pd.DataFrame:
    """enc_tani / enc_cos (encoder bit probabilities vs candidate Morgan bits; 0 without probs) and analog_score
    (mcos^2-weighted Tanimoto to spectral neighbours; 0 without neighbours), one row per SMILES."""
    from casmi.analogs import analog_score
    from casmi.fingerprints import morgan_packed
    smiles = list(smiles)
    n = len(smiles)
    fps = morgan_packed(smiles)
    out = pd.DataFrame({'smiles': smiles, 'enc_tani': np.zeros(n), 'enc_cos': np.zeros(n),
                        'analog_score': np.zeros(n)})
    if n == 0:
        return out
    if enc_probs is not None:
        from casmi.ltr import encoder_features   # lazy: pulls lightgbm
        e = encoder_features(fps, np.asarray(enc_probs, np.float32))
        out['enc_tani'], out['enc_cos'] = e['enc_tani'], e['enc_cos']
    if neigh_smiles is not None and len(neigh_smiles):
        out['analog_score'] = analog_score(fps, morgan_packed(list(neigh_smiles)),
                                           np.asarray(neigh_mcos, float)).astype(float)
    return out


def merge_tail(base, generated, n_slots: int, max_out: int = 25) -> list:
    """First max_out - n_slots identities of `base`, then up to n_slots `generated` ones new to the list, then the
    rest of `base`, then the rest of `generated`, up to max_out (identity-deduplicated, unparseable dropped)."""
    out, seen = [], set()

    def take(seq, limit):
        added = 0
        for s in seq:
            if len(out) >= max_out or added >= limit:
                break
            k = identity(s)
            if k is None or k in seen:
                continue
            seen.add(k)
            out.append(s)
            added += 1

    take(base, max_out - n_slots)
    take(generated, n_slots)
    take(base, max_out)
    take(generated, max_out)
    return out


ROW_COLUMNS = ['smiles', 'formula', 'gen_depth', 'gen_parent_tani', 'gen_parent_rank', 'gen_parent_kind', 'enc_cos',
               'enc_tani', 'analog_score', 'nb_tani_max', 'nb_tani_top1', 'gen_score', 'gen_rank']
PARENT_KINDS = {'rule': 0, 'enc': 1, 'analog': 2}


def candidate_rows(parents, parent_rank, parent_kind, targets, probs, neigh_smiles, neigh_mcos, exclude_smiles=(),
                   max_depth: int = 2, max_products: int = 20000, time_budget: float = None,
                   top_n: int = 200) -> pd.DataFrame:
    """Generated candidates of one molecule as ranker rows (ROW_COLUMNS), best `top_n` by gen_score.

    `parent_rank` / `parent_kind` (PARENT_KINDS values) describe each parent; `exclude_smiles` (e.g. the pool rows)
    are dropped after stereo-free canonicalisation. Features: enc_cos / enc_tani (casmi.ltr.encoder_features; 0
    without `probs`), analog_score / nb_tani_max / nb_tani_top1 against the spectral neighbours exactly as
    casmi.ranker.candidate_frame computes them for pool rows, the edit depth and the Tanimoto to the parent.
    gen_score = enc_tani + analog_score (the 'mix' score of the reachability study); gen_rank is 0-based."""
    from casmi.analogs import analog_score_from_matrix
    from casmi.fingerprints import morgan_packed, tanimoto_matrix
    empty = pd.DataFrame({c: pd.Series(dtype=object if c in ('smiles', 'formula') else float) for c in ROW_COLUMNS})
    gen = generate(parents, targets, max_depth=max_depth, max_products=max_products, time_budget=time_budget)
    if len(gen):
        banned = set()
        for s in exclude_smiles:
            m = _clean_parent(s)
            if m is not None:
                banned.add(Chem.MolToSmiles(m))
        gen = gen[~gen['smiles'].isin(banned)].reset_index(drop=True)
    if len(gen) == 0:
        return empty
    fps = morgan_packed(gen['smiles'].tolist())
    pfps = morgan_packed([parents[i] for i in gen['parent']])
    inter = np.bitwise_count(fps & pfps).sum(-1, dtype=np.int64)
    union = np.bitwise_count(fps | pfps).sum(-1, dtype=np.int64)
    out = gen[['smiles', 'formula']].copy()
    out['gen_depth'] = gen['path'].str.count(r'\+').to_numpy() + 1
    out['gen_parent_tani'] = np.divide(inter, union, out=np.zeros(len(gen)), where=union > 0)
    out['gen_parent_rank'] = np.asarray(parent_rank, float)[gen['parent'].to_numpy()]
    out['gen_parent_kind'] = np.asarray(parent_kind, float)[gen['parent'].to_numpy()]
    out = score_rows(out, fps, probs, neigh_smiles, neigh_mcos)
    out = out.sort_values('gen_score', ascending=False, kind='stable').head(top_n).reset_index(drop=True)
    out['gen_rank'] = np.arange(len(out), dtype=float)
    return out[ROW_COLUMNS]


def score_rows(out: pd.DataFrame, fps, probs, neigh_smiles, neigh_mcos) -> pd.DataFrame:
    """Adds enc_cos / enc_tani, analog_score / nb_tani_max / nb_tani_top1 (as candidate_frame computes them for pool
    rows) and gen_score = enc_tani + analog_score to `out` (rows aligned with the packed fingerprints `fps`)."""
    from casmi.analogs import analog_score_from_matrix
    from casmi.fingerprints import morgan_packed, tanimoto_matrix
    out = out.copy()
    out['enc_cos'], out['enc_tani'] = 0.0, 0.0
    if probs is not None and len(out):
        from casmi.ltr import encoder_features   # lazy: pulls lightgbm
        e = encoder_features(fps, np.asarray(probs, np.float32))
        out['enc_cos'], out['enc_tani'] = e['enc_cos'], e['enc_tani']
    out['analog_score'], out['nb_tani_max'], out['nb_tani_top1'] = 0.0, 0.0, 0.0
    if neigh_smiles is not None and len(neigh_smiles) and len(out):
        mcos = np.asarray(neigh_mcos, float)
        t = tanimoto_matrix(morgan_packed(list(neigh_smiles)), fps)
        out['analog_score'] = analog_score_from_matrix(t, mcos).astype(float)
        out['nb_tani_max'] = t.max(0).astype(float)
        out['nb_tani_top1'] = t[int(np.argmax(mcos))].astype(float)
    out['gen_score'] = out['enc_tani'] + out['analog_score']
    return out


def canonical(smiles):
    """Stereo-free canonical SMILES (None if unparseable or multi-fragment), the key generate() deduplicates on."""
    m = _clean_parent(smiles)
    return Chem.MolToSmiles(m) if m is not None else None
