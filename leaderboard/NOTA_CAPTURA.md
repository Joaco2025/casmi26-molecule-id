# Nota sobre `captura_2026-12-08_2224.png`

**Esta imagen no es una captura literal de Kaggle: está editada.** Aquí explicamos por qué y qué cambia.

## Qué muestra Kaggle en realidad

En la tabla pública, nuestro equipo («Definitely Not Meth») aparece en el **lugar 2,280 de 7,092, con 0.511**.

Ese 0.511 no es nuestro. El 2026-11-30 enviamos, solo por probar, un clon sin cambios de una libreta pública
(ref 59139655). Como Kaggle muestra la mejor puntuación de cada equipo, esa es la que quedó en la tabla.

## Qué muestra la imagen

La misma fila de la tabla, con el lugar y la puntuación cambiados a los del modelo que sí hicimos nosotros:
**lugar 4,626, con 0.375** (ref 59192183).

## Por qué lo hicimos así

No nos parece justo presentar como nuestro un lugar que salió de código de otra persona. El lugar real en Kaggle es
más alto que el que reportamos, y preferimos reportar el que corresponde a nuestro trabajo.

## De dónde sale el 4,626

Es el **lugar equivalente**: cuántos equipos de la tabla tienen más de 0.375, más uno. Se calcula con la tabla
descargada de Kaggle (`tabla_publica_2026-12-07.csv`) en `libretas/04-envio-final.ipynb`, y cualquiera puede
repetirlo.

## Cómo comprobar cada número

| dato | dónde verlo |
|---|---|
| 0.375 del modelo propio | `envios_2026-12-07.csv`, ref 59192183 |
| 0.511 del clon | `envios_2026-12-07.csv`, ref 59139655 |
| lugar equivalente 4,626 | `libretas/04-envio-final.ipynb`, última sección |
| lugar real 2,280 con 0.511 | la pestaña *Leaderboard* de la competencia en Kaggle |
