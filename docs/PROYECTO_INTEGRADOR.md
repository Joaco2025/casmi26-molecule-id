<!--
REGLA DE EDICIÓN (fijada por el usuario el 2026-11-24):
Este archivo solo lo modifica la sesión de Claude Code que lo creó
(sesión 9f6b2609-ab69-4d36-95d3-bbd5a889e703, chat "proyecto integrador").
Cualquier otra sesión o agente de Claude lo LEE pero NO lo edita, mueve ni renombra;
si cree que hay que cambiar algo, se lo dice al usuario. El usuario sí puede editarlo a mano.
La misma regla está en CLAUDE.md.
-->

# Proyecto integrador — Reconocimiento de Patrones

> **Solo lectura para cualquier sesión de Claude que no sea la sesión `9f6b2609-ab69-4d36-95d3-bbd5a889e703`.**
> Este proyecto (CASMI 2026 en Kaggle) fue elegido como proyecto final de la clase. Abajo está el enunciado del profesor, copiado tal cual, y al final las consecuencias prácticas para este repo.

## Enunciado

Participar en serio en una competencia de aprendizaje automático, documentarlo en un repositorio abierto y defenderlo en persona.

En el proyecto tu equipo entra a una competencia de Kaggle y trata de hacerlo lo mejor posible. Lo difícil de una competencia no es entrenar un modelo, sino saber si de verdad es mejor que el anterior sin sobreajustar el leaderboard. Por eso, además del lugar en la tabla, se califica cómo trabajaron: cómo validaron, qué probaron, qué funcionó, qué no y por qué.

### Las competencias

Escoge una de estas cuatro competencias. Son de aprendizaje automático clásico (no de modelos de lenguaje), son difíciles y usan lo que vemos en el curso.

| Competencia | Datos | Métrica | Unidades | Por qué |
|---|---|---|---|---|
| RSNA Knee Abnormality Detection | Resonancias magnéticas de rodilla | AUC ROC promedio de 12 hallazgos | 3, 6 | Clasificación multietiqueta de imágenes médicas con redes convolucionales y transferencia. Es una competencia de código: la libreta corre en Kaggle con GPU, sin internet y en menos de 9 horas. |
| ROGII: Wellbore Geology Prediction | Registros de pozos horizontales (rayos gamma y trayectoria) | RMSE | 1, 5, 7 | Predecir, pie por pie, la posición geológica de un pozo a partir de su señal de rayos gamma y la de un pozo de referencia. Pide pensar con cuidado en la validación (por pozo) y en atributos de señales. |
| Predicting Soil Grain Size Distributions from Images | Fotos de muestras de suelo | Distancia de Wasserstein (EMD) entre curvas | 3, 6 | Predecir la curva granulométrica de un suelo a partir de fotos de celular. Hay solo 24 muestras para entrenar y la prueba usa otras cámaras: aquí la validación y el sobreajuste son el problema. |
| **Enveda CASMI 2026: Molecule ID from Mass Spectra** (la nuestra) | Espectros de masas | MRR@25 | 3, 5, 6 | Identificar una molécula a partir de su espectro: para cada espectro se propone una lista ordenada de 25 candidatas. Sigue abierta hasta el 14 de diciembre de 2026. Es una competencia de código (la libreta corre en Kaggle, sin internet, en menos de 9 horas). |

**El lugar en la tabla.** Enveda sigue abierta: tu lugar es el de tu equipo en la tabla pública el día de la entrega. Las otras tres ya cerraron, pero aceptan envíos tardíos (late submissions), que reciben su puntuación pública y privada aunque no aparecen en la tabla. En ese caso tu lugar es el lugar equivalente: el que tendrías en la tabla privada final con tu puntuación privada. La tabla se descarga desde la pestaña Leaderboard.

### Entrega

| | Cuándo | Qué se sube a Teams |
|---|---|---|
| Entrega | **30 de noviembre de 2026** | Liga al repositorio público en GitHub, captura de tu mejor envío con su puntuación y captura de la tabla donde se vea tu lugar (o el lugar equivalente). |
| Defensa oral | Después de la entrega | Nada. Se agenda una cita por equipo. |

Se califica el repositorio tal como está el 30 de noviembre de 2026 (el último commit antes de las 23:59).

### Reglas

- **Cuenta de Kaggle.** El README dice el usuario de Kaggle de cada integrante, para poder verificar los envíos.
- **Las reglas de Kaggle se respetan.** Si la competencia no permite publicar los datos, el repositorio trae un script que los descarga con la API de Kaggle en lugar de los datos.
- **Repositorio abierto en GitHub**, con licencia abierta (MIT o similar). Cada integrante sube sus propios commits.
- **Código propio.** Puedes leer y aprender de las libretas y discusiones públicas de la competencia, pero si usas una idea o un fragmento de código de alguien, lo citas con su liga. Copiar una libreta pública y enviarla no es un proyecto.
- **Uso de IA declarado en el README:** para qué se usó y en qué partes.

### Qué debe tener el repositorio

```
proyecto/
├── README.md            # el reporte del proyecto (ver abajo)
├── pyproject.toml       # entorno con uv (o requirements.txt con versiones)
├── datos/descargar.py   # descarga los datos con la API de Kaggle
├── libretas/
│   ├── 01-exploracion.ipynb
│   ├── 02-validacion-y-linea-base.ipynb
│   ├── 03-modelos.ipynb
│   └── 04-envio-final.ipynb
├── src/                 # funciones reutilizables (atributos, validación, modelos)
├── experimentos.csv     # bitácora: un renglón por experimento
└── leaderboard/         # capturas de la tabla y de tus envíos
```

El `README.md` es el reporte. Debe contestar, **en este orden**:

1. **El problema.** Qué se predice, con qué datos, con qué métrica y por qué esa métrica tiene sentido para ese problema.
2. **Los datos.** Qué encontraron en la exploración que cambió lo que hicieron: distribuciones, faltantes, desbalance, estructura temporal o por grupos, diferencias entre entrenamiento y prueba.
3. **La validación.** Cómo separaron los datos para validar, por qué esa partición imita a la de la competencia, y una tabla que compare la puntuación en validación con la del leaderboard público en varios envíos. Si no se parecen, qué creen que pasa.
4. **La línea base y la ruta de mejora.** El modelo más simple razonable y cada mejora importante después, con su puntuación en validación. Incluye lo que no funcionó.
5. **El modelo final.** Qué es, sus hiperparámetros y cómo se eligieron, y cuánto tarda en entrenar.
6. **El resultado.** Puntuación del envío final (pública y privada, si la hay), lugar en la tabla o lugar equivalente, número de equipos y las capturas correspondientes.
7. **Qué harían con más tiempo.**
8. **Equipo y uso de IA.** Qué hizo cada integrante y para qué usaron asistentes de IA.
9. **Cómo reproducirlo.** Los comandos, en orden, para pasar de un repositorio recién clonado al archivo `submission.csv`.

### Cómo se califica

El proyecto vale 100 puntos: 60 por el repositorio, 15 por el resultado en la competencia y 25 por la defensa oral.

#### Repositorio (60 puntos)

| Criterio | Puntos | Completo | Parcial | Insuficiente |
|---|---|---|---|---|
| Validación | 15 | La partición imita a la de la competencia, sin fugas; la tabla de validación contra leaderboard está y se discute. | Validación razonable pero sin justificar o sin comparar con el leaderboard. | Se elige el modelo mirando el leaderboard o hay fuga de información. |
| Ruta de modelado | 15 | Línea base, mejoras medidas una por una, bitácora completa con lo que no funcionó, búsqueda de hiperparámetros con validación. | Varios modelos sin bitácora o sin línea base. | Un solo modelo sin comparación. |
| Exploración | 10 | Gráficas que responden preguntas concretas y conclusiones que se usan después en los atributos o la validación. | Exploración sin conclusiones. | Exploración mínima. |
| Reproducibilidad | 10 | Se sigue el README y se obtiene el envío final sin tocar nada; entorno con versiones y semillas fijas. | Corre con arreglos menores. | No corre. |
| Reporte | 10 | El README contesta los nueve puntos de forma clara y honesta. | Faltan puntos o es confuso. | Sin reporte. |

#### Resultado en la competencia (15 puntos)

Se cuenta por tu lugar (o lugar equivalente) como porcentaje del total de equipos de la tabla:

| Lugar | Puntos |
|---|---|
| 10 % superior | 15 |
| 25 % superior | 12 |
| 50 % superior | 9 |
| Mejor que una línea base trivial (por ejemplo, predecir el promedio) | 6 |
| Al menos un envío válido | 3 |

#### Defensa oral (25 puntos, individual)

Cada integrante contesta preguntas sobre cualquier parte del repositorio, no solo la que hizo: qué hace una función, por qué se eligió una validación, qué pasaría si se cambia algo, cómo se interpreta una gráfica.

## Consecuencias para este repo (notas de la sesión del proyecto integrador)

- **Fecha dura:** el repo se califica en su último commit antes del **2026-11-30 23:59**; la competencia sigue hasta el 2026-12-14. Lo que se haga después del 30 no cuenta para la clase.
- **Rama de entrega:** la estructura pedida vive en la rama `entrega` (worktree `/lustre/home/jcastro/casmi26/entrega`), para no romper los jobs ni las sesiones que trabajan en `fase2` sobre `code/`. `entrega` se actualiza fusionando `fase2`.
- **Validación (15 pts):** el arnés de 3 clases (`scripts/run_validation.py`), los holdouts honestos, el bootstrap pareado y la tabla arnés↔LB de `reports/lb_log.md` son exactamente lo que pide el criterio "Completo". Hay que contarlo bien en el README, incluido por qué el arnés sobreestimó varias veces.
- **Ruta de modelado (15 pts):** `experimentos.csv` se arma a partir de `reports/lb_log.md`, los ledgers y los informes `reports/fase3_*.md`, incluidas las líneas cerradas sin ganancia.
- **Exploración (10 pts):** falta una libreta con gráficas que respondan preguntas concretas (clases del test, aductos, energías, masas, solapamiento train/test).
- **Reproducibilidad (10 pts):** el camino completo (pool de 92 M de PubChem, encoder en GPU, LTR) es largo; el README tiene que dar los comandos en orden y el atajo con los assets ya construidos.
- **Reglas que chocan y hay que decidir con el usuario:** (a) publicar el código en un repo público mientras la competencia sigue abierta (reglas de Kaggle sobre compartir código: lo público debe estar disponible para todos los participantes); (b) "cada integrante sube sus propios commits" y los usuarios de Kaggle de cada integrante; (c) el uso de IA, que en este proyecto es intensivo, se declara completo en el README.
