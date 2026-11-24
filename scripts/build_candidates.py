"""Build data/artifacts/candidates.parquet from PubChem Extras, COCONUT lite and the train structures.

One row per standard InChIKey first block (ik14), sorted by monoisotopic mass. Sources are the files written
by scripts/download_external.sh; nothing produced by other participants is used.
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from casmi.chem import formula_mass  # noqa: E402

MASS_MIN, MASS_MAX = 150.0, 1200.0
FORMULA_RE = '((C|H|N|O|P|S|F|Cl|Br|I|Si|B|Se)[0-9]*)+'


def _local_frame(df: pd.DataFrame, smiles: str, ik: str, formula: str) -> pd.DataFrame:
    df = df.rename(columns={smiles: 'smiles', ik: 'ik14', formula: 'formula'})[['smiles', 'ik14', 'formula']]
    df = df.dropna()
    df = df[~df['smiles'].str.contains('.', regex=False)]
    df = df[df['formula'].str.fullmatch(FORMULA_RE) & df['formula'].str.match(r'C([^a-z]|$)')]
    df = df.assign(ik14=df['ik14'].str[:14], mono_mass=df['formula'].map(formula_mass))
    return df[df['mono_mass'].between(MASS_MIN, MASS_MAX)].drop_duplicates('ik14')


def build(external, train, out, memory_limit='8GB', temp_dir='data/tmp', threads=8, row_group_size=1_000_000,
          pubchem=True):
    external, out = Path(external), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'; SET temp_directory='{temp_dir}'; "
                f"SET threads={threads}; SET preserve_insertion_order=false;")

    coconut = _local_frame(pd.read_csv(external / 'coconut_lite.csv.gz',
                                       usecols=['canonical_smiles', 'standard_inchi_key', 'molecular_formula']),
                           'canonical_smiles', 'standard_inchi_key', 'molecular_formula')
    tr = con.execute(f"SELECT DISTINCT normalized_smiles, inchikey14, molecular_formula "
                     f"FROM read_parquet('{train}')").df()
    tr = _local_frame(tr, 'normalized_smiles', 'inchikey14', 'molecular_formula')
    con.register('coconut', coconut)
    con.register('train', tr)

    def tsv(name, cols):
        spec = ', '.join(f"'{c}': '{t}'" for c, t in cols)
        return f"read_csv('{external / name}', delim='\t', header=false, quote='', escape='', columns={{{spec}}})"

    if not pubchem:
        con.execute("CREATE TEMP TABLE pubchem (cid BIGINT, ik14 VARCHAR, smiles VARCHAR, formula VARCHAR, "
                    "mono_mass DOUBLE, n_sid INTEGER, n_pmid INTEGER)")
    else:
        _pubchem_table(con, external, tsv)
    _write(con, out, row_group_size)
    con.close()


def _pubchem_table(con, external, tsv):
    con.execute(f"""
    CREATE TEMP TABLE pubchem AS
    SELECT cid, left(k.ik, 14) AS ik14, s.smiles, m.formula, m.mono AS mono_mass,
           coalesce(n.n_sid, 0) AS n_sid, coalesce(p.n_pmid, 0) AS n_pmid
    FROM {tsv('CID-Mass.gz', [('cid', 'BIGINT'), ('formula', 'VARCHAR'), ('mono', 'DOUBLE'), ('exact', 'DOUBLE')])} m
    JOIN {tsv('CID-SMILES.gz', [('cid', 'BIGINT'), ('smiles', 'VARCHAR')])} s USING (cid)
    JOIN {tsv('cid_ik.tsv.gz', [('cid', 'BIGINT'), ('ik', 'VARCHAR')])} k USING (cid)
    LEFT JOIN {tsv('cid_nsid.tsv.gz', [('cid', 'BIGINT'), ('n_sid', 'INTEGER')])} n USING (cid)
    LEFT JOIN (SELECT cid, count(DISTINCT pmid) AS n_pmid
               FROM {tsv('CID-PMID.gz', [('cid', 'BIGINT'), ('pmid', 'BIGINT'), ('type', 'INTEGER')])}
               GROUP BY cid) p USING (cid)
    WHERE m.mono BETWEEN {MASS_MIN} AND {MASS_MAX}
      AND regexp_full_match(m.formula, '{FORMULA_RE}')
      AND regexp_matches(m.formula, '^C([^a-z]|$)')
      AND strpos(s.smiles, '.') = 0
      AND NOT regexp_matches(s.smiles, '\\[[0-9]')  -- isotopically labelled CIDs share ik14 but not the mass
    """)


def _write(con, out, row_group_size):
    con.execute(f"""
    COPY (
      WITH u AS (
        -- tie-break key: source priority (train < pubchem < coconut), then lowest PubChem CID
        SELECT ik14, smiles, formula, mono_mass, n_sid, n_pmid, false AS in_coconut, false AS in_train,
               2 * 10000000000 + cid AS prio
        FROM pubchem
        UNION ALL SELECT ik14, smiles, formula, mono_mass, 0, 0, true, false, 3 * 10000000000 FROM coconut
        UNION ALL SELECT ik14, smiles, formula, mono_mass, 0, 0, false, true, 1 * 10000000000 FROM train
      ), g AS (
        SELECT ik14, arg_min(smiles, prio) AS smiles, arg_min(formula, prio) AS formula,
               arg_min(mono_mass, prio) AS mono_mass, max(n_sid)::INTEGER AS n_sid,
               max(n_pmid)::INTEGER AS n_pmid, bool_or(in_coconut) AS in_coconut, bool_or(in_train) AS in_train
        FROM u GROUP BY ik14
      )
      SELECT smiles, ik14, formula, mono_mass, n_sid, n_pmid, in_coconut, in_train,
             (ln(1 + n_sid) + ln(1 + n_pmid))::FLOAT AS pop
      FROM g ORDER BY mono_mass
    ) TO '{out}' (FORMAT parquet, ROW_GROUP_SIZE {row_group_size}, COMPRESSION zstd)
    """)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--external', default='data/external')
    ap.add_argument('--train', default='data/train.parquet')
    ap.add_argument('--out', default='data/artifacts/candidates.parquet')
    ap.add_argument('--memory-limit', default='8GB')
    ap.add_argument('--temp-dir', default='data/tmp')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--no-pubchem', action='store_true', help='COCONUT + train only (small local pool)')
    args = ap.parse_args()
    t0 = time.time()
    build(args.external, args.train, args.out, args.memory_limit, args.temp_dir, args.threads,
          pubchem=not args.no_pubchem)
    df = duckdb.sql(f"SELECT count(*) n, sum(in_coconut::INT) coco, sum(in_train::INT) tr "
                    f"FROM read_parquet('{args.out}')").fetchall()[0]
    print(f'rows={df[0]:,} in_coconut={df[1]:,} in_train={df[2]:,} seconds={time.time() - t0:,.0f}', flush=True)


if __name__ == '__main__':
    main()
