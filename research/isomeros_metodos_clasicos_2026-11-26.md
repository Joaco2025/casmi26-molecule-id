# Cómo distinguen isómeros los métodos clásicos, y qué nos dice para el 0.346 → 0.55 (2026-11-26)

Investigación de escritorio, sin jobs. Pregunta: el ~95 % de lo que perdemos en la clase 2 son isómeros de la misma fórmula; ¿cómo lo resolvieron los métodos que ganaron CASMI antes, y qué de eso no hemos probado? Complementa `research/github_sota.md` (modelos), `research/forum_digest.md` (foro) y `research/analisis_notebooks.md` (notebooks públicos).

## 1. Lo que ganaba en los CASMI anteriores

- **CASMI 2016** ([resumen oficial](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5368104/)):
  - **Solo con el espectro** (categoría 2): ganó CSI:IOKR, de aprendizaje automático (espectro → huella de la molécula, con árboles de fragmentación), con el 41 % de los retos.
  - **Con metadatos** (categoría 3): ganó MS-FINDER con el 76 %. Los metadatos son sobre todo qué tan conocida y citada es la molécula.
- **Combinar varios jueces** ([Blaženović et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5445034)): MAGMa+ + CFM-ID + «importancia del compuesto» llegan al 87 % en el reto. La conclusión de los autores es que lo que decide es cómo se usan los metadatos, los pesos y la forma de combinar herramientas, no una herramienta en sí.
- **MetFrag 2.4.5** ([Ruttkies et al. 2019](https://link.springer.com/content/pdf/10.1186/s12859-019-2954-7.pdf)): una puntuación bayesiana sobre fragmentación combinatoria más metadatos pasa de 5 a 21 aciertos en el primer lugar sobre los mismos datos.
- **MS-FINDER** ([Tsugawa et al. 2016](https://escholarship.org/uc/item/7j99861b)):
  - **Qué hace:** fragmentación con nueve reglas de reordenamiento de hidrógeno, más energía de enlace, exactitud de masa y conexión entre fragmentos.
  - **Cobertura de las reglas:** explican el 78–85 % de los picos de MassBank y GNPS.
  - **Resultado:** el isómero correcto queda en el top 3 en el 82 % de los casos de MassBank.
- **CASMI 2022** ([resultados Fiehn](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results)): 500 compuestos fuera de las librerías. Lo mejor publicado es la fórmula (≈95 % correcta, Dührkop); no encontré un ganador claro en la estructura.

**Lectura.** La receta clásica tiene tres partes: un juez del espectro (huella o fragmentación), una combinación de varios jueces y, sobre todo, **un prior de «qué tan conocida es la molécula»**. Ese prior explica el salto de 41 % a 76 %.

## 2. Por qué esa receta no se traslada a este concurso

- **El prior de popularidad es una trampa aquí.** En enveda-np-examples la respuesta queda #1 por popularidad el 67 % de las veces, y en las moléculas de enveda-180 sin espectro público, ~0 % ([748068, 748524] en el foro). En CV da +0.50 y en el tablero +0.075.
- **El host diseñó el test justo así:** su negocio es la «química oscura» (moléculas poco conocidas), y su modelo propio [MS2Mol](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc) y su benchmark EnvedaDark (226 productos naturales que no están en las bases grandes) van de eso.
- **Conclusión:** la parte de la receta que más pesaba en CASMI (los metadatos) aquí casi no vale. Lo que queda es **el juez del espectro**, y ahí está la pelea.

## 3. El contexto biológico, la otra mitad de los metadatos

- [Rutz et al. 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6824209/) reordena candidatos por cercanía taxonómica: si el candidato se ha reportado en la misma especie, género o familia que la muestra. El F1 sube entre 1.5 y 7 veces sobre MS-FINDER, SIRIUS e ISDB.
- **Aquí no sabemos el organismo de cada molécula del test** (está sin verificar si hay algo en `test.parquet`; el foro no menciona organismo). La versión que sí aplica es otra: «¿se parece este candidato a la química que mide Enveda?». Por ejemplo, la frecuencia de su clase química o de su andamio entre las moléculas de train.
  - **Riesgo:** en el arnés las verdades de c2 salen de train, así que hay que calcularlo fuera de fold por identidad o se filtra.
  - **Antecedente en contra:** el foro reporta que las flags de pertenencia a bases curadas «lucen bien en holdout y perjudican en el LB» [743254].

## 4. Lo que el foro ya probó para separar isómeros

- **Siete intentos dirigidos dieron ~0 marginal** sobre un ranker fuerte [742055]: MetFrag-lite +0.0025, conectividad, profundidad de CE, pérdidas neutras, ICEBERG como feature +0.0015 y ring-cut.
- **Los «bloqueadores» no son vecinos de la verdad:** la mediana de Tanimoto entre la verdad y el ganador equivocado es 0.48, o sea andamios distintos con la misma fórmula. El espectro debería poder distinguirlos, pero los jueces actuales no lo hacen bien en estos datos.
- **Parsimonia de fragmentación** (cuántos cortes hacen falta): +0.023 fuera de muestra y nada en el LB [743254].
- **ICEBERG entrenado con MassSpecGym:** +0.02 aparente y ~0 real cuando se evalúa fuera de MSG [748524]. En nuestro arnés, +0.015 con el juez, y no cabe en CPU en el kernel.

## 5. Cuenta de servilleta: ¿dónde están los 0.55?

Proporción de clases estimada por la comunidad (sin confirmar): 16 % / 45 % / 39 % [741597]; otra estimación da 28 / 20 / 52 [748524].

- **Con 16 / 45 / 39:**
  - clase 1 casi perfecta ≈ 0.15;
  - clase 2 al nivel del oráculo de recall del foro (MRR ≈ 0.73) ≈ 0.33;
  - clase 3 en cero.

  Total ≈ **0.48**, que coincide con el techo de los notebooks públicos (~0.50).
- **Para llegar a 0.55:**
  - **sacar puntos en la clase 3:** con un ~15 % de MRR ahí bastan unos +0.06;
  - **o separar isómeros mucho mejor que todos:** una clase 2 por encima de ~0.85.
- **El top 10 no publica notebooks**, y ninguno de sus miembros es autor de los ~1,000 notebooks públicos. Su ventaja no es la receta pública pulida: es una pieza que el público no tiene.

**Dos hipótesis para el top** (no son excluyentes):

- **H1, un juez de isómeros en el dominio del instrumento.**
  - **El problema:** todo lo público (ICEBERG, GLACIER, MIST) está entrenado con espectros de otros instrumentos (MassSpecGym). No hay espectros timsTOF de productos naturales en librerías públicas [756504]. **El único dato del instrumento del test es `train.parquet`**, y el host lo trata como open source: «any model trained on it is fine».
  - **Lo que haría el top:** un forward model (estructura → espectro) o un juez de pares de isómeros afinado con train.parquet.
  - **Nosotros:** lo hicimos para el encoder (espectro → huella), no para un forward model.
- **H2, generación que funciona en la clase 3.**
  - **Lo que hay:** FRIGID (autorizado, necesita GPU), ediciones de análogos con un filtro por espectro y el decoder huella → estructura (MIST + MolForge, 28–31 % top-1 en MSG según su paper).
  - **Lo que dice el foro:** nadie reporta ganancias de clase 3 en el público. Se especula que la clase 3 pesa más en el privado [755039].

## 6. Lo que no hemos probado y sale de esta investigación

1. **Kernel de Kaggle con GPU (T4).**
   - **Qué desbloquea:** hoy corremos en CPU. Con GPU caben ICEBERG, FRIGID y un juez neuronal más grande.
   - **Estado:** `reports/fase3_portfolio_informe.md` ya lo señalaba y nunca se hizo.
   - **Por verificar:** que las reglas del concurso permitan GPU dentro de las 9 h; heliosli usa una segunda T4, así que parece que sí.
2. **Forward model afinado con los espectros timsTOF de train.**
   - **Qué es:** ICEBERG o FraGNNet reentrenado o afinado con `train.parquet`, con pliegues por identidad para no filtrar las verdades del arnés. Es H1.
   - **Costo:** días de GPU en yuca. Es la apuesta grande de la Fase 3 que nunca se empezó.
3. **Juez entrenado directamente en pares de isómeros.**
   - **Qué es:** dado el espectro y dos candidatos de la misma fórmula, ¿cuál es? Se entrena con train.parquet, con negativos de la misma fórmula sacados de PubChem ∪ COCONUT.
   - **Por qué podría ganar:** nuestro ranker aprende a ordenar listas enteras, y este juez pondría toda su capacidad en la confusión que cuesta el 95 %. `casmi/judge.py` (J512) va en esa dirección y dio +0.011; falta ver si un modelo más fuerte en GPU rinde más.
4. **Prior de «química de Enveda»** (sección 3): barato y medible en el arnés, con el riesgo de filtración indicado.

## 7. Siguiente paso barato antes de cualquiera de estos

- **Calcular el techo por etapa en el arnés de producción.** Con la selección actual, cuánta verdad llega al ranker y cuánto MRR ganaría un ranker perfecto dentro de la misma fórmula, por clase.
- **Leer a mano 30–40 fallos de c2′.** ¿Qué tipo de molécula gana en lugar de la verdad? ¿Qué diferencia de fragmentos hay?

Con eso se decide entre H1 y H2 con datos, no con intuición.
