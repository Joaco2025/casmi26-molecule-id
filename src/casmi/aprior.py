"""Adduct prior: which adduct forms a structure is recorded with depends on its chemistry (acids deprotonate,
amines protonate, sugars take sodium or lose water...), and that is evidence about the structure that the MS/MS
spectrum does not carry. A per-adduct classifier p(adduct recorded | structure) is trained on the timsTOF
library of train.parquet; a candidate is scored by the log-likelihood of the adduct pattern of the query."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

N_BITS = 1024
_SMARTS = {'acid': '[CX3](=O)[OX2H1,OX1-]', 'sulf_phos': '[S,P](=O)(=O)[OX2H1,OX1-]',
           'amine_basic': '[NX3;H2,H1,H0;!$(NC=[O,S,N]);!$(N-a);!$(N-S(=O))]', 'n_arom_basic': '[nX2]',
           'quat_n': '[N+,n+;!$([N+]-[O-])]', 'phenol': 'c[OX2H1]', 'hydroxyl': '[CX4][OX2H1]',
           'amide': 'C(=O)[NX3]', 'ester': 'C(=O)O[#6]', 'ether': '[#6][OX2][#6]', 'carbonyl': '[CX3]=O',
           'nitro': '[N+](=O)[O-]', 'halogen': '[F,Cl,Br,I]', 'sulfur': '[#16]'}
_PATTERNS = None
_GEN = None
DESCRIPTORS = ['mw', 'logp', 'tpsa', 'hbd', 'hba', 'rotb', 'rings', 'arom_rings', 'charge', 'frac_sp3', 'n_o', 'n_n']
N_FEATURES = N_BITS + len(DESCRIPTORS) + len(_SMARTS)
FEATURE_NAMES =[f'mc{i}' for i in range(N_BITS)] + DESCRIPTORS + [k for k in _SMARTS if k != 'acid'
                                                                    and k != 'sulfur'] + ['acid', 'sulfur']


def _setup():
    global _PATTERNS, _GEN
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
        _PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in _SMARTS.items()}


def _one(smiles: str) -> np.ndarray:
    out = np.zeros(N_FEATURES, np.float32)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return out
    out[:N_BITS] = np.minimum(_GEN.GetCountFingerprintAsNumPy(mol), 15)
    d = [Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol), Lipinski.NumHDonors(mol),
         Lipinski.NumHAcceptors(mol), Lipinski.NumRotatableBonds(mol), rdMolDescriptors.CalcNumRings(mol),
         rdMolDescriptors.CalcNumAromaticRings(mol), Chem.GetFormalCharge(mol),
         rdMolDescriptors.CalcFractionCSP3(mol), sum(a.GetSymbol() == 'O' for a in mol.GetAtoms()),
         sum(a.GetSymbol() == 'N' for a in mol.GetAtoms())]
    out[N_BITS:N_BITS + len(d)] = d
    counts = {k: len(mol.GetSubstructMatches(p)) for k, p in _PATTERNS.items()}
    for j, name in enumerate(FEATURE_NAMES[N_BITS + len(d):]):
        out[N_BITS + len(d) + j] = counts[name]
    return out


def adduct_features(smiles_list) -> np.ndarray:
    """[n, N_FEATURES] float32: Morgan counts (radius 2, 1024, clipped at 15), global descriptors and counts of
    ionisable / polar groups. An unparsable SMILES gives a zero row."""
    _setup()
    return np.stack([_one(s) for s in smiles_list]) if len(smiles_list) else np.zeros((0, N_FEATURES), np.float32)


def pattern_loglik(p: np.ndarray, observed, considered):
    """(pos, full) per candidate row of `p` [n, adducts]: pos = sum of log p over the observed adducts; full adds
    log(1 - p) for the considered adducts that were not observed."""
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    obs = sorted(set(observed))
    rest = sorted(set(considered) - set(obs))
    pos = np.log(p[:, obs]).sum(1) if obs else np.zeros(len(p))
    full = pos + (np.log(1 - p[:, rest]).sum(1) if rest else 0.0)
    return pos, full


def lock_top1(base, fused) -> np.ndarray:
    """Row order where the base ranker's first row stays first and the others follow the fused score
    (leader-safe composition: a new signal only re-orders ranks 2 and below)."""
    base, fused = np.asarray(base, float), np.asarray(fused, float)
    lead = int(np.argmax(base)) if len(base) else 0
    rest = [i for i in np.argsort(-fused, kind='stable') if i != lead]
    return np.array([lead] + rest, dtype=int) if len(base) else np.zeros(0, int)
