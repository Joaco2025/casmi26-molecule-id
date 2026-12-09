# ICEBERG afinado con espectros timsTOF de train — en curso (2026-11-27)

**El objetivo** es subir la precisión de ICEBERG al separar la verdad de su mejor isómero. Hoy está en 0.64–0.76, y la palanca es la que mide `techos_isomeros_2026-11-26.md`: c2′ puede pasar de 0.54 a 0.85 con un juez de isómeros perfecto. **La idea** es afinar el simulador con espectros del mismo instrumento que el test (timsTOF), a partir de los pesos de MassSpecGym.

## Datos

- **Lo que hay en train** (`profile_instruments.py`, job 2250585): enveda-180 tiene **1,153,785 espectros timsTOF de 182,941 estructuras**, y enveda-np-examples 1,184 de 250. El resto de train es Orbitrap/QTOF de otras librerías.
- **Aviso sobre el arnés:** las preguntas de c2′/c2″/c3 de v3.1 son espectros Orbitrap/QTOF. Para medir en el instrumento correcto se usan las clases timsTOF: c1 y c2b de v2h, y el panel np2.
- **El conjunto honesto** (`scripts/build_iceberg_tims.py`, `jobs/casmi_iceberg_tims_data.slurm`, job 2250599): `data/artifacts/iceberg_tims_s60k`.
  - **Qué entra:** 60,000 estructuras y 119,304 espectros [M+H]+ de una sola energía, con a lo más 2 por estructura y CE distintas primero. Hay 5 % de validación por estructura.
  - **Qué se excluye:** `encoder_excl_v31.json`, `encoder_excl.json`, las verdades de v2, v2h, v3, v3.1, v3.1np, v3.1nph y v3.1x, y las estructuras de enveda-np-examples.
  - **Tiempos:** construirlo tardó 13 min, MAGMa 15 min y las subfórmulas 2 min.

## Código

- `scripts/iceberg_finetune_gen.py` y `scripts/iceberg_finetune_inten.py`: el `train_gen.py` y el `train_inten.py` de ms-pred solo reanudan una corrida y no pueden partir de pesos ajenos. Estos envoltorios usan su mismo pipeline de datos y su mismo modelo, y cambian solo la inicialización. Reportan la pérdida de validación antes y después.
- `jobs/casmi_iceberg_finetune.slurm` (generador) y `jobs/casmi_iceberg_finetune_inten.slurm`. Este último corre predict_gen, luego add_dag_intens, luego el afinado de intensidades.
- `scripts/make_iso_pairs.py` + `scripts/iso_pairs_eval.py` + `jobs/casmi_iso_pairs.slurm`: pares verdad contra mejor isómero de las clases timsTOF, calificados con ICEBERG MSG y con los checkpoints afinados. Para cada par se mide quién prefiere la verdad, con un IC pareado.

## Resultados hasta ahora (prueba chica: 2,000 estructuras, 3,978 espectros, 2 épocas)

| pieza | pérdida de validación timsTOF antes → después |
|---|---|
| generador (job 2250598) | 0.222 → 0.206 (−7 %) |
| intensidades (job 2250611, DAGs del generador chico) | 0.359 → 0.327 (−9 %) |

Prueba de pares, la fracción de pares en que el modelo prefiere la verdad:

| clase (timsTOF) | n | MSG | generador chico | intensidades chicas |
|---|---|---|---|---|
| v2h c1 | 1034 | 0.766 | — | 0.760 (−0.006) |
| v2h c2b | 924 | 0.639 | 0.641 (+0.002) | 0.654 (**+0.015 [−0.004, +0.035]**) |
| panel np2 | 615 | 0.759 | 0.761 (+0.002) | 0.763 (+0.003) |

Con 4 mil espectros no hay diferencia significativa. Las intensidades apuntan en la dirección correcta en c2b.

## Generador afinado completo (3 épocas, job 2250609 → pares job 2250695): **peor que MSG, ruta del generador cerrada**

| clase (timsTOF) | n | MSG | generador afinado 3 ép. | Δ [IC95] |
|---|---|---|---|---|
| v2h c1 | 1034 | 0.766 | 0.728 | **−0.038 [−0.061, −0.014]** |
| v2h c2b | 924 | 0.639 | 0.645 | +0.006 [−0.014, +0.027] |
| panel np2 | 615 | 0.759 | 0.738 | −0.021 [−0.052, +0.011] |

- **Lectura:** baja la pérdida contra los árboles MAGMa de timsTOF, pero eso no se traduce en separar mejor la verdad de su isómero; en c1 empeora con significancia. Lo más probable es que aprenda las preferencias de MAGMa, no de la fragmentación real. Queda el generador MSG.
- Con 4 épocas (`runs/2250696/gen/best.ckpt`) se mide por completitud en el job 2250729, y no se sigue entrenando.

## Caídas del 2026-11-27/28 y arreglo

- Los jobs 2250609 (16:26), 2250615 y 2250696 (los dos a las 00:23, en nodos distintos) murieron igual: `OSError` o `BrokenPipeError` en los sockets de multiprocessing del DataLoader.
- **Causa:** el `TMPDIR` por defecto del job está en `/hpc/scratch` (Lustre compartido), y ese sistema de archivos cortó los sockets. No es del código ni de un nodo.
- **Arreglo** (commit f44856c): `TMPDIR` en `/tmp` local del nodo, en los dos jobs de afinado.
- **Reuso:** el job de intensidades acepta `DAGS=` para no repetir las 15 h de predict_gen. El relanzamiento es el job 2250728, con los DAGs de `runs/2250615/preds_inten.hdf5` y 5 épocas de unas 2.3 h.

## En curso

- **job 2250609:** generador afinado con los 119k espectros (6 épocas de unas 3 h en 64 CPU, pérdida de partida 0.2212). **Cayó** tras 3 épocas (9.5 h) por un `OSError: [Errno 5]` en un socket de multiprocessing del DataLoader, en amdcpu-hpc-01: es del nodo, no del código. Quedaron `runs/2250609/gen/best.ckpt` y `last.ckpt` (15:59).
  - **job 2250695:** pares con ese generador de 3 épocas, con las intensidades de MSG.
  - **job 2250696:** 3 épocas más desde `last.ckpt` (`INIT=`), excluyendo amdcpu-hpc-[01-04,10].
- **job 2250615 → 2250728:** intensidades afinadas con los 119k espectros, sobre DAGs del generador MSG. predict_gen tardó 15 h y la pérdida de partida es 0.369. Son 113,334 espectros de train y 5,970 de validación.
- **Al terminar:** `jobs/casmi_iso_pairs.slurm` con GEN_FT y/o INTEN_FT. Si un checkpoint pasa el corte de pares, el veredicto en el arnés lo da `GEN_CKPT=… INTEN_CKPT=… jobs/iceberg_swap_eval.sh` (de la sesión del kernel GPU, commit c85c6aa). Son 4 jobs de unas 1.3 h más la comparación pareada contra MSG; se lee la tabla «vs ref». Subir K de 50 a 200 no aporta (+0.0018 frente a +0.0020): la ganancia tiene que venir de un ICEBERG mejor.
- **Criterio de corte:** si el par completo no sube al menos +0.03 en c2b y en np2 sobre MSG, la ruta se cierra. Si sube, el siguiente paso es meterlo como juez en el ranker, medirlo en el arnés y llevarlo al kernel con GPU (la sesión del kernel GPU).

## Revisión en época 1 de intensidades (job 2250748, 2026-11-28)

Checkpoint `runs/2250728/inten_ep1/last.ckpt` (copia de la época 0 completa, 2 h 23 min por época), generador MSG, pares verdad contra mejor isómero:

| clase | n | MSG | afinado ép. 1 | Δ [IC 95 %] |
|---|---|---|---|---|
| v2h c1 | 1034 | 0.766 | 0.693 | **−0.073 [−0.103, −0.043]** |
| v2h c2b | 924 | 0.639 | 0.738 | **+0.100 [+0.068, +0.132]** |
| panel np2 | 615 | 0.759 | 0.676 | **−0.083 [−0.120, −0.044]** |

- **Regla de la época 1:** cancelar si c2b < +0.015 *y* np2 no se mueve. c2b pasa de sobra, así que el job sigue.
- **Lectura:** el cambio no parece una mejor discriminación sino una especialización. El conjunto de afinado viene de enveda-180, una librería de química tipo cribado (182 mil estructuras), y c2b se le parece. c1 y np2, más de productos naturales, caen con fuerza. El examen es de productos naturales de Enveda, y np2 es su mejor proxy.
- **Pronóstico para el corte final** (+0.03 en c2b *y* en np2): falla, salvo que np2 se recupere en las épocas siguientes.

## Corte final: intensidades afinadas, 5 épocas (job 2250899, 2026-11-29)

Checkpoint `runs/2250728/inten/best.ckpt` (5 épocas en 12 h 08 min; val_loss 0.200, desde 0.369), generador MSG,
pares verdad contra mejor isómero (`iso_pairs_v2h_2250899.json`, `iso_pairs_np2_2250899.json`):

| clase | n | MSG | afinado | Δ [IC 95 %] | época 1 |
|---|---|---|---|---|---|
| v2h c1 | 1034 | 0.766 | 0.679 | **−0.087 [−0.115, −0.059]** | −0.073 |
| v2h c2b | 924 | 0.639 | 0.766 | **+0.128 [+0.093, +0.162]** | +0.100 |
| panel np2 | 615 | 0.759 | 0.657 | **−0.102 [−0.140, −0.065]** | −0.083 |

- **No pasa el corte** (+0.03 en c2b *y* en np2): np2 cae −0.10. **Ruta cerrada.**
- Entrenar más ahondó la especialización: c2b, que es química de cribado como enveda-180, sube; c1 y np2, que son productos naturales, bajan más que en la época 1.
- Es lo mismo que reportó el foro: afinar con timsTOF bajó el LB de 0.337 a 0.328.
- **Variante sin probar:** usar el afinado solo en las moléculas parecidas a enveda-180 y MSG en las demás.
  - c2b es el 47 % de los pares v2h, pero el examen es de productos naturales y la ganancia dependería de un clasificador de "tipo de química".
  - Solo se abriría con un diagnóstico de población en el LB.
