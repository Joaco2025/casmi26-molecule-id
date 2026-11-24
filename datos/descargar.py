"""Descarga los datos de la competencia con la API oficial de Kaggle.

Las reglas de la competencia no permiten redistribuir los datos, así que el repositorio no los trae.

Uso (desde la raíz del repo, con el token en ~/.kaggle/access_token o ~/.kaggle/kaggle.json):

    uv run python datos/descargar.py            # deja train.parquet, test.parquet y sample_submission.csv en data/

Registra tamaño y sha256 de cada archivo en data/external/SOURCES.md (procedencia, regla de reproducibilidad).
"""
import argparse
import datetime as dt
import hashlib
import zipfile
from pathlib import Path

COMPETENCIA = 'enveda-CASMI26-molecule-id-mass-spectra'
ARCHIVOS = ('train.parquet', 'test.parquet', 'sample_submission.csv')
RAIZ = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()


def registrar(destino: Path) -> None:
    fuentes = RAIZ / 'data' / 'external' / 'SOURCES.md'
    fuentes.parent.mkdir(parents=True, exist_ok=True)
    if not fuentes.exists():
        fuentes.write_text('| file | url | downloaded (UTC) | bytes | sha256 |\n|---|---|---|---|---|\n')
    ahora = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    with open(fuentes, 'a') as f:
        for nombre in ARCHIVOS:
            p = destino / nombre
            f.write(f'| {nombre} | kaggle competitions download {COMPETENCIA} | {ahora} | {p.stat().st_size} | {sha256(p)} |\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--destino', default=str(RAIZ / 'data'), help='carpeta de salida (por defecto data/)')
    args = ap.parse_args()
    destino = Path(args.destino)
    destino.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi  # import tardío: --help funciona sin token
    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(COMPETENCIA, path=str(destino), quiet=False)

    for z in destino.glob('*.zip'):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(destino)
        z.rename(z.with_suffix('.zip.descargado'))  # no se borra nada; se puede quitar a mano

    faltan = [n for n in ARCHIVOS if not (destino / n).exists()]
    if faltan:
        raise SystemExit(f'faltan archivos tras la descarga: {faltan}')
    registrar(destino)
    print('listo:', ', '.join(str(destino / n) for n in ARCHIVOS))


if __name__ == '__main__':
    main()
