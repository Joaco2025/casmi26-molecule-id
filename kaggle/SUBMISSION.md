# Submission CASMI 2026 — paquete para el laptop

Contenido del zip:

| carpeta | qué es | se sube con |
|---|---|---|
| `dataset/` | assets del notebook: `code/` (casmi, scripts), `library/`, `analogs/`, `candidates.parquet`, `SOURCES.md` y `dataset-metadata.json` (id `jqnx25/casmi26-ruta3-assets`) | `kaggle datasets version` |
| `kernel/` | el notebook (script) `infer.py` y `kernel-metadata.json` (id `jqnx25/casmi26-ruta3-infer`, sin internet, usa el dataset de assets y la rueda de RDKit) | `kaggle kernels push` |

`infer.py` usa por defecto `pop=1,coconut=0,lib=2,analog=10` y busca los assets en `/kaggle/input` por nombre de archivo.

## Pasos (desde la carpeta donde descomprimiste)

1. Nueva versión del dataset (sube unos 500 MB):

   ```bash
   kaggle datasets version -p dataset --dir-mode zip -m "phase 1.5: analog index, reduced pool"
   ```

2. Espera a que el dataset esté `ready`:

   ```bash
   kaggle datasets status jqnx25/casmi26-ruta3-assets
   ```

3. Sube y ejecuta el kernel:

   ```bash
   kaggle kernels push -p kernel
   ```

4. Espera a que termine (`complete`) y revisa el log. Debe decir `weights=RankWeights(pop=1.0, coconut=0.0, lib=2.0, analog=10.0) analogs=on` y `submission valid`. Si aparece `analogs DISABLED` o `WARNING ... analog`, **no envíes**: la submission saldría sin análogos.

   ```bash
   kaggle kernels status jqnx25/casmi26-ruta3-infer
   ```

   ```bash
   kaggle kernels output jqnx25/casmi26-ruta3-infer -p kernel_output
   ```

5. Envía la versión que acaba de correr (consume 1 de 5 diarias). `<N>` es el número de versión del kernel que muestra Kaggle:

   ```bash
   kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k jqnx25/casmi26-ruta3-infer -v <N> -f submission.csv -m "phase 1.5 analog=10, reduced pool"
   ```

   Alternativa por la web: abre el notebook en Kaggle → *Submit to competition* sobre la última versión.

## Qué esperar

- Submission anterior (fase 1, mismo pool reducido, sin análogos): público 0.166.
- Proyección para esta: ~0.30 (rango 0.22–0.36).
- Tiempo: 224 s en yuca con 4 workers; en Kaggle puede tardar más, pero lejos del límite.
