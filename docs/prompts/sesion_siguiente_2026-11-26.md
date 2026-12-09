# Traspaso para la siguiente sesión (2026-11-26) — CASMI 2026

Lee primero `CLAUDE.md` y `docs/CONTEXTO_YUCA.md` (sección 12). Esto resume lo que la sesión de auditoría aprendió entre el 24 y el 26 de noviembre y la ruta que recomienda. Detalle: `reports/auditoria_2026-11-24.md`, `reports/lecciones_curso_2026-11-24.md`, `reports/lecciones_curso_2026-11-25_addendum.md`, `reports/lb_log.md`.

## 1. Dónde estamos

- **Mejor público: 0.346** (ref 58898379, dataset `kaggle/assets/v2026-11-25-fase3g-mixr500`, modelo `data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone`). Linaje público ≈ 0.505, líder ≈ 0.55. Entrega del curso: 2026-11-30. Cierre de Kaggle: 2026-12-14.
- **Reparto exacto del score** (diagnósticos por partición sobre el modelo de 0.321): con hit de librería **0.103**; sin hit y primer candidato en COCONUT **0.172**; sin hit y primer candidato fuera de COCONUT **0.046**. El test se parece a la clase c2′ del arnés (productos naturales poco populares, sin espectro público), no a c2″ (sintéticos solo-PubChem).
- El lado con hit está cerca de su techo. Los ~0.16 que faltan frente al linaje están en ordenar candidatos sin espectro de referencia.

## 2. Qué llega al tablero y qué no (medido con envíos)

| llegó | Δ público | no llegó | Δ público |
|---|---|---|---|
| análogos espectrales | +0.061 | quitar el prefijo de librería | +0.001 |
| pool completo (PubChem) | +0.023 | fragmentos | ≈ 0 |
| ranker LTR + encoder | +0.043 | COCONUT primero | −0.010 |
| selección ampliada de candidatos | +0.019 | panel timsTOF en el entrenamiento | −0.003 |
| **mezcla de entrenamiento v2h ∪ v3.1, 500 rondas** | **+0.025** | | |

Regla práctica: **llegan los cambios en los datos con que se entrena el ranker y en qué candidatos ve; no llegan las reglas ni las señales añadidas encima.** Una ganancia de c2′ en la validación cruzada llegó al público a razón de ~0.4 (c2′ +0.063 → +0.025).

## 3. Medido offline y cerrado (no repetir)

- Atlas ICEBERG de PubChem: c2′ +0.04, nulo en timsTOF (la verdad está retenida por NIST'23 en el 73 % de los casos). Cerrado; nada del atlas entra en ningún modelo.
- Prior de aductos: clasificadores buenos (AUC 0.79–0.96), nulo como señal de ranking.
- Ranker: más capacidad, bagging, xendcg, DART, lineal, pesos por clase: nada o peor. 2000 candidatos y generación con 20 s: nada. Fragmentos al top-300 y primera etapa con la mezcla: solo c2″ (+0.02 a +0.03), que es el lado de 0.046.
- Panel timsTOF en el entrenamiento: +0.063 en ese panel fuera de fold, −0.003 en el público. El panel (productos naturales populares) no representa al test.
- Dónde se pierde la verdad en c2′: llega a puntuarse 0.887; top-100 de la primera etapa 0.818; top-100 final 0.858; MRR@25 0.54. El margen está en ordenar, no en el recall.

## 4. Ruta recomendada: multiplicar las moléculas tipo c2′ con que se entrena el ranker

**Por qué esta y no otra.**

1. El trozo más grande del score (0.172) es de tipo c2′.
2. El único cambio reciente que subió el tablero fue añadir c2′, c2″ y c3 al entrenamiento del ranker.
3. El ranker entrena con **solo 1,000 moléculas c2′** (200 × 5 semillas de `holdout_v31_s*`), y hay **23,653 candidatas** a c2′ en train ∩ COCONUT (`data/artifacts/holdout_v3_meta/c2p_bins.parquet`, log `logs/casmi-holdouts-v3_2247385.out`). De ellas, ~5,600 están en la lista de exclusión del encoder de producción (`data/artifacts/encoder_excl.json`): unas **4,500 se pueden usar ya de forma honesta**, sin reentrenar encoders.
4. La curva de aprendizaje global daba c2′ +0.011 por duplicación de *todo* el entrenamiento; con la clase 1 se vio que cada clase depende sobre todo de sus propios ejemplos (quitarle dos tercios le cuesta −0.04). Falta medir esa dependencia para c2′: es el paso 0.

**Pasos.**

0. **Prueba de pendiente: hecha, y la ruta pasa el corte** (jobs 2249919–22, `reports/lessons/slope_*.json`). MRR de c2′ fuera de fold según cuántas de sus 1,000 moléculas entran al entrenamiento:

   | moléculas c2′ en el entrenamiento | c2′ MRR | Δ frente a las 1,000 [IC95] |
   |---|---|---|
   | 0 | 0.438 | −0.098 [−0.113, −0.083] |
   | 250 | 0.488 | −0.047 [−0.060, −0.035] |
   | 500 | 0.507 | −0.028 [−0.038, −0.019] |
   | 1,000 (hoy) | 0.536 | — |

   La última duplicación (500 → 1,000) dio **+0.028**, más que la anterior (+0.019): **la curva no se aplana**. Extrapolando sin optimismo, las ~4,500 moléculas honestas disponibles (5.5×) podrían dar c2′ +0.04 a +0.07; es extrapolación, hay que medirlo. Dos efectos cruzados a vigilar: las c2′ también ayudan a c2 popular (sin ellas cae −0.020), y c1 sube un poco cuando hay menos c2′ (+0.008 a +0.011), así que al añadir muchas hay que mirar que c1 no baje. La clase c2 popular también depende de sus propios ejemplos (con la mitad cae −0.044): ampliar esa clase es la misma ruta.
1. **Construir holdouts solo de c2′** con las candidatas honestas que quedan: `scripts/make_holdouts_v3.py --stage build --require-encoder-excluded --avoid <todos los holdouts existentes>` (`jobs/casmi_holdouts_v3.slurm`). Semillas nuevas, prefijo nuevo; no hace falta respetar los bins del arnés, pero anotar cuántas caen en los bins escasos (poco populares y lejos de la librería), que son los más parecidos al test.
2. **Predicciones del encoder de producción** para esas consultas (`jobs/casmi_enc_pred.slurm`) y **export con el modelo de producción y todas las features**: `jobs/casmi_export_topn.slurm` con `MODEL="selG=<ruta absoluta>/data/artifacts/ltr_gen_sel_v1_pop_top100"`, `EXTRA_ARGS="--n 1200 --select 500,800,1 --dump-cols <las 57 columnas de runs/2248346/topn/meta.json>"` (pasar las variables con `export` y `--export=ALL`: las comas rompen `--export=ALL,VAR=`).
3. **Validación cruzada** con `scripts/ltr_union_cv.py`: `--topn v2h=runs/2248731/topn v31=runs/2248346/topn c2x=<export nuevo> --rounds 500 --ref reports/lessons/prod_P1_mix_r500.json`. Lo que importa es `v31:c2p` (y que c1 y c2 popular no empeoren). Los pliegues son por identidad, así que las moléculas nuevas nunca validan contra sí mismas.
4. **Si c2′ sube con IC > 0:** entrenar el modelo final con `scripts/train_ltr_from_exports.py --like data/artifacts/ltr_gen_sel_v1_pop_top100 --rounds 500 --prior {"prefix":"none"}`, preparar el dataset con `jobs/casmi_stage_assets.slurm` (enlaces duros, casi sin disco), verificar (`jobs/casmi_infer_timing_gen.slurm`, `cmp` del `model.txt`, `diff -rq casmi <assets>/code/casmi`, suite completa) y dejar el traspaso en `docs/CONTEXTO_YUCA.md` para la sesión de envíos.
5. **Si el paso 3 confirma la pendiente, la inversión grande:** encoders por pliegues (cada encoder excluye una quinta parte de las 23,653 candidatas y sus vecinas ≥ 0.85) para poder usar todas, sobre todo los bins escasos, donde hoy solo hay 3–30 moléculas honestas por bin.

**Qué esperar, sin vender humo.** Si duplicar las c2′ da +0.02 en c2′ fuera de fold, al público serían ~+0.01 (ruido por envío ±0.02). El salto solo llega si la pendiente es fuerte y se escala hasta 5–20× con encoders por pliegues. Es una apuesta de varios días, no un envío.

**Diagnóstico que conviene gastar (1 al día, lo manda la sesión de envíos):** repetir `no_lib_hit&top1_coconut` sobre el modelo de 0.346 para saber en qué lado cayó el +0.025. Kernel `infer.py` con `PRIOR_OVERRIDE = {'answer_if': 'no_lib_hit&top1_coconut'}`; hace falta un dataset con ese modelo y el código actual (el de `fase3g-mixr500` es anterior a las particiones compuestas).

## 5. Método (lo que costó aprender)

- **Elegir con los mismos datos infla.** El atlas pasó de +0.13 (21 moléculas) a +0.04 (200). Fijar la variante antes y guardar un conjunto de confirmación.
- Validar **fuera de fold por identidad** y con las **features del modelo de producción** (exports `runs/2248731/topn` v2h, `runs/2248346/topn` v3.1, `runs/2248922/topn` panel timsTOF). Las semillas reservadas s3–4 ya están gastadas en el entrenamiento.
- El test visible es un placeholder (copias de train): no sirve para validar ni para estimar la mezcla. Para «ver» el oculto solo hay particiones del tablero (`casmi.gen_rank._answered`; se combinan con `&`).
- El panel np2 no predice el tablero: +0.13 con el prefijo y +0.063 con el panel dieron ≈ 0 en público.

## 6. Operación en yuca (trampas reales)

- **Nada de Python en el login node**, ni un heredoc vacío (`python3 - <<EOF`): la sesión anterior lo hizo tres veces por reflejo. Todo por `sbatch` (`jobs/casmi_py.slurm` con `SCRIPT=` y `ARGS=`). `du` sobre árboles grandes, también en un job (`jobs/disk_usage.slurm`).
- **Guardarraíl:** bloquea comandos que contengan las palabras `eval` o `su` aunque estén dentro de un texto. Para escribir informes en español usar la herramienta de edición, no heredocs de Bash. `scontrol update` está prohibido: para mover un job propio, `scancel <id>` y reenviar.
- **Nodos:** muchos fallan en el prólogo (`amdcpu-hpc-13` a `-16`, `-18` a `-21`, `-24`; el 26-11 había más drenando). Un job en `RUNNING` con razón `Prolog`, o sin log tras varios minutos, está atascado: cancelar el propio y reenviar con `--exclude=`. Mirar `sinfo` antes de lanzar tandas grandes.
- **Disco:** la cuota es por usuario e incluye la copia compartida en `/lustre/proyectos/p082/casmi26` y los `_to_delete/`. Claude no borra nada: mueve a `_to_delete/` y el usuario borra. Los zips de `runs/` no hacen falta (se envía desde `kaggle/assets/<versión>`).
- **Envíos:** esta línea de trabajo no envía. Lo hace la sesión «Submissions a Kaggle desde Yuca». Las aprobaciones del usuario se le pasan citadas literalmente y se anotan en `docs/CONTEXTO_YUCA.md`.
- **GitHub:** `main` publicado es la rama `entrega` (otra estructura, la lleva la sesión del proyecto integrador). La rama `fase2` tiene decenas de commits sin subir; el push necesita que el usuario ponga su token (`git -C ~/casmi26/code push github fase2`).

## 7. Herramientas que quedaron listas

- `scripts/ltr_union_cv.py`: validación cruzada del ranker sobre varios exports, con `--params`, `--bag`, `--train-frac`, `--class-frac`, `--permute`, `--recall-at`, `--stage1-features` (simulación de la cascada), `--model linear`, `--ref`.
- `scripts/train_ltr_from_exports.py`: entrena el ranker final desde exports y arma el directorio del modelo con enlaces duros.
- `scripts/signal_fusion_eval.py`: valor de cualquier señal nueva por candidato (fusión libre y con el primero bloqueado).
- `kaggle/inference/infer.py`: `PRIOR_OVERRIDE` (un dataset sirve para varios kernels).

## 8. Lecciones que no son técnicas

### Sobre el tablero

- **Se vale preguntarle al tablero, y fue lo más informativo que se hizo.** El test visible es un placeholder y el arnés nunca vio el test real. Dos envíos de diagnóstico por partición dijeron de dónde sale el score, con números exactos, y cambiaron las prioridades más que una semana de experimentos offline.
- **Un envío normal no es una medición.** Con ±0.02 de ruido, un +0.001 o un −0.003 no dicen nada. Solo las particiones dan números limpios, porque comparan las mismas predicciones.
- **Preguntar no es lo mismo que ajustar.** Usar el tablero para saber cómo es el test es legítimo; usarlo para elegir umbrales es sobreajustar a 125 moléculas.

### Sobre validar

- **El arnés es un modelo del test, no el test.** Acertó cuando el cambio era de datos de entrenamiento y falló cuando era una regla o una señal nueva. Hay que calibrarlo con cada envío: qué tipo de cambio se traslada y cuál no.
- **Las primeras lecturas mienten.** El atlas pasó de +0.13 con 21 moléculas a +0.04 con 200. Lo destapó fijar la variante antes y guardar un conjunto de confirmación.
- **«En dominio» no garantiza que prediga.** El panel timsTOF parecía el mejor proxy del test y falló dos veces (+0.13 y +0.063 en el panel, ≈ 0 en público).
- **Un resultado nulo bien medido vale.** Cerrar el atlas, los aductos y los pesos por clase en horas evitó perseguirlos días.

### Sobre qué funciona

- **Los datos le ganaron al ingenio.** Cinco ideas ingeniosas dieron cero. Lo que subió fue cambiar con qué entrena el ranker.
- **Lo aburrido ganó.** El mejor resultado salió de aplicar una clase del curso: medir la curva de aprendizaje y ver que la parada temprana cortaba pronto.
- **El «salto gigantesco» no apareció.** Hubo un +0.025. Pedir un salto empuja a creerse las primeras lecturas optimistas; conviene pedir experimentos baratos con criterio de parada.
- **Medir dónde está el problema antes de atacarlo.** Se gastaron días en fragmentos y sintéticos, y el diagnóstico dijo después que ese lado aporta 0.046.

### Sobre trabajar con varias sesiones

- **Separar quién mide de quién envía funcionó.** Obligó a dejar cada candidato verificado y por escrito; el contexto compartido hizo de contrato entre sesiones.
- **Lo que no está escrito no existe.** Otra sesión dio por muerto un job que seguía corriendo. El traspaso va en archivos, no en lo que una sesión «recuerda».
- **Las reglas duras tienen un costo que paga el usuario.** «No borrar nada» evitó desastres, pero llenó el disco dos veces y le tocó limpiarlo a él.
- **El guardarraíl acertó y falló.** Paró un `scontrol update` que no correspondía, y también bloqueó textos por contener ciertas palabras. En ambos casos lo correcto fue no rodearlo y contarlo.
- **No poder hacer algo a veces es lo correcto.** El push a GitHub no salió por falta de credenciales, y no era papel de Claude ir a buscar un token.

### Errores de la sesión anterior, para no repetirlos

- **Anunciar antes de confirmar.** Se dijo que 500 rondas era «lo aprovechable» y con el entrenamiento real no se sostenía; se recomendó el panel timsTOF y no subió. Decir «sin confirmar» hasta que lo esté.
- **Subestimar tiempos.** La descarga del atlas iba a ser 3 horas y fueron 8.
- **Repetir la misma falta.** Tres veces un `python3` vacío en el login node, por reflejo. Reportarlo no bastó para dejar de hacerlo.
- **Lanzar con prisa.** Un export salió sin dos argumentos del original. Releer el comando antes de enviar.

### Más de fondo

- **No sabemos qué es el test.** Cada envío es un experimento sobre el mundo, no sobre el modelo. La distancia al líder (0.35 contra 0.55) no la explica nada de lo medido: lo más probable es que tengan algo que no vemos, no que seamos peores en lo que sí vemos.
- **Moverse no es avanzar.** «No quedarse de brazos cruzados» produjo treinta jobs y una sola mejora. Lo que más rindió fue parar a preguntar dónde estaba el score.
- **Para el curso, esto ya es el proyecto.** Lo que se califica es cómo se validó, qué se probó, qué falló y por qué. La historia del atlas y la de los diagnósticos por partición son mejor material de defensa que una centésima más.
