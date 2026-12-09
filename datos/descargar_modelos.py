"""Descarga los modelos entrenados del envío final (0.375) con la API oficial de Kaggle.

Uso (desde la raíz del repo, con el token en ~/.kaggle/access_token o ~/.kaggle/kaggle.json):

    uv run python datos/descargar_modelos.py     # deja encoder/, ltr/, ltr_enc/, ltr_gen/ y head/ en data/modelos/

Qué baja: el dataset público `jqnx25/casmi26-modelos-ens4-head` (351 MB): los cuatro encoders de espectros, los
rankers LightGBM y la etapa de cabeza.

Qué NO baja, y por qué: la librería espectral, el índice de análogos y el pool de candidatos. Los tres contienen o
derivan de los datos de la competencia, y sus reglas (sección 4.b) no permiten redistribuirlos a quien no participa.
Al terminar, el script lista esas piezas y cómo se obtiene cada una.
"""
import argparse
from pathlib import Path

DATASET = 'jqnx25/casmi26-modelos-ens4-head'
RAIZ = Path(__file__).resolve().parents[1]
ESPERADO = ('encoder', 'ltr', 'ltr_enc', 'ltr_gen', 'head')

FALTA = """
Lo que este script no puede bajar (contiene o deriva de los datos de la competencia):

  pieza                      se reconstruye con                         necesita
  -------------------------  -----------------------------------------  ------------------------------------------
  librería espectral         scripts/build_library.py                   data/train.parquet (datos/descargar.py)
  índice de análogos         scripts/build_analogs.py                   la librería
  pool de candidatos (92 M)  scripts/download_external.sh +             PubChem y COCONUT (públicos) + train;
                             scripts/build_candidates.py                32 CPU y ~96 GB de RAM

Para tener los datos de la competencia hay que unirse a ella en Kaggle (aceptar sus reglas) y correr
datos/descargar.py. Los artefactos ya construidos están en datasets privados del equipo
(jqnx25/casmi26-gpu-assets-ens4-head, jqnx25/casmi26-iceberg-msg); al cierre de la competencia (2026-12-14)
revisaremos con las reglas del organizador si se pueden publicar completos.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--destino', default=str(RAIZ / 'data' / 'modelos'), help='carpeta de salida (por defecto data/modelos/)')
    args = ap.parse_args()
    destino = Path(args.destino)
    destino.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi  # import tardío: --help funciona sin token
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(DATASET, path=str(destino), unzip=True, quiet=False)

    faltan = [n for n in ESPERADO if not (destino / n).is_dir()]
    if faltan:
        raise SystemExit(f'faltan carpetas tras la descarga: {faltan}')
    total = sum(p.stat().st_size for p in destino.rglob('*') if p.is_file())
    print(f'listo: {destino} ({total / 1e6:.0f} MB): ' + ', '.join(ESPERADO))
    print(FALTA)


if __name__ == '__main__':
    main()
