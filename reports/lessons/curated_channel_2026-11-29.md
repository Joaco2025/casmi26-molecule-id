# Canal curado (LOTUS, PubChemLite, ChEBI, LIPID MAPS) en el arnés — 2026-11-29

Job 2250959 (`jobs/casmi_curated_channel.slurm`, `scripts/curated_channel.py`, commit 28f5101). Tests: job 2250954 (rojo), 2250957 (9 verdes).
Datos: `reports/lessons/curated_channel_2250959.json`. Tabla de pertenencia: `data/artifacts/curated_e4_v1/curated.parquet` (no versionada).

## 1. Conjuntos construidos

| fuente | filas crudas | ik14 distintos |
|---|---|---|
| LOTUS (tripletes estructura-organismo-referencia) | 674,454 | 151,895 |
| PubChemLite exposomics | 469,602 | 469,602 |
| ChEBI (campo `INCHIKEY` del SDF) | — | 139,775 |
| LIPID MAPS (`inchi_key`) | 50,850 | 44,126 |
| unión | | 676,072 |

`cur4` = LOTUS ∪ PCL ∪ ChEBI ∪ LMSD (sin COCONUT); `cur5` = `cur4` ∪ COCONUT. Un candidato está marcado si su
`std_ik14(smiles)` o su `ident` cae en el conjunto. OOF de producción (runs/2250563), 50 filas por molécula por `cv`, 8,450 moléculas.

## 2. Pertenencia: verdad (si está en la lista) / rank 1 / todos los top-25

| clase | LOTUS | `cur4` | COCONUT | `cur5` |
|---|---|---|---|---|
| v31:c1 | 0.815 / 0.789 / 0.196 | 1.000 / 0.972 / 0.245 | 0.996 / 0.976 / 0.314 | 1.000 / 0.979 / 0.327 |
| v2h:c2 (popular) | 0.399 / 0.380 / 0.154 | 0.745 / 0.695 / 0.254 | **1.000** / 0.917 / 0.372 | 1.000 / 0.922 / 0.383 |
| v31:c2p (c2′) | 0.346 / 0.341 / 0.176 | 0.548 / 0.523 / 0.251 | **0.998** / 0.862 / 0.423 | 0.998 / 0.866 / 0.431 |
| v31:c2q (c2″) | 0.001 / 0.012 / 0.012 | 0.007 / 0.030 / 0.023 | 0.004 / 0.042 / 0.085 | 0.009 / 0.045 / 0.087 |
| v2h:c2b | 0.000 / 0.001 / 0.004 | 0.001 / 0.006 / 0.007 | 0.000 / 0.013 / 0.036 | 0.001 / 0.014 / 0.036 |
| v31:c3 | 0.421 / 0.327 / 0.168 | 0.827 / 0.514 / 0.247 | **0.996** / 0.671 / 0.367 | 0.996 / 0.687 / 0.380 |

(PCL, ChEBI y LMSD por separado están en el JSON; PCL y ChEBI se comportan casi igual que `cur4`, LMSD es ~1/3 de eso.)

Moléculas con rank 1 equivocado y verdad en la lista (`cur4`): verdad curada y ganador no / ganador curado y verdad no:

| clase | n | verdad sí, ganador no | ganador sí, verdad no |
|---|---|---|---|
| v31:c1 | 103 | 0.262 | 0.000 |
| v2h:c2 | 324 | 0.123 | 0.077 |
| v31:c2p | 395 | 0.182 | **0.190** |
| v31:c3 | 183 | 0.306 | 0.060 |
| v31:c2q | 288 | 0.017 | 0.017 |

## 3. Reordenamientos (Δ pareado vs base, IC95 bootstrap por cluster de verdad; base v3.2 = 0.3612)

Selección; las 50 configuraciones están en el JSON.

| config | v3.2 | v31:c1 | v2h:c2 | v31:c2p | v31:c2q | v31:c3 |
|---|---|---|---|---|---|---|
| hard `cur4` libre | −0.0160 [−0.0199, −0.0124] | +0.0098 | −0.0366 | −0.0717 | −0.1037 | +0.0335 |
| hard `cur4` rank 1 fijo | +0.0024 [+0.0012, +0.0036] | +0.0040 | +0.0032 [−0.0008, +0.0070] | −0.0021 [−0.0078, +0.0036] | −0.0064 | +0.0177 |
| hard LOTUS libre | −0.0283 [−0.0330, −0.0238] | −0.0137 | −0.0768 | −0.0827 | −0.0595 | +0.0016 |
| **soft `cur4` λ=0.5 libre** | **+0.0039 [+0.0025, +0.0052]** | +0.0032 [+0.0010, +0.0061] | +0.0085 [+0.0028, +0.0140] | +0.0055 [−0.0014, +0.0124] | −0.0002 | +0.0123 |
| soft `cur4` λ=1 libre | +0.0041 [+0.0023, +0.0059] | +0.0051 [+0.0021, +0.0085] | +0.0070 [−0.0002, +0.0140] | +0.0013 [−0.0083, +0.0114] | −0.0013 | +0.0196 |
| **soft `cur4` λ=1 rank 1 fijo** | **+0.0027 [+0.0019, +0.0034]** | +0.0025 [+0.0011, +0.0041] | +0.0056 [+0.0028, +0.0083] | +0.0027 [−0.0007, +0.0061] | −0.0003 | +0.0100 |
| soft `cur4` λ=2 rank 1 fijo | +0.0033 [+0.0023, +0.0043] | +0.0033 | +0.0054 [+0.0020, +0.0089] | +0.0021 [−0.0023, +0.0066] | −0.0015 | +0.0160 |
| soft LOTUS λ=0.5 libre | +0.0024 [+0.0010, +0.0037] | +0.0032 | +0.0063 [+0.0005, +0.0122] | +0.0045 [−0.0014, +0.0106] | −0.0003 | +0.0031 |
| soft LOTUS λ=0.5 rank 1 fijo | +0.0012 [+0.0007, +0.0017] | +0.0015 | +0.0022 [+0.0001, +0.0044] | +0.0024 [+0.0001, +0.0047] | −0.0003 | +0.0029 |
| gate `cur4` m=0.5 libre | +0.0024 [+0.0010, +0.0036] | +0.0018 | +0.0050 | +0.0029 [−0.0034, +0.0096] | +0.0001 | +0.0083 |
| *soft `cur5` λ=2 libre (fuga)* | *+0.0112 [+0.0094, +0.0131]* | +0.0073 | +0.0243 | +0.0340 | −0.0218 | +0.0300 |
| *lineage λ=1 libre (NP = LOTUS ∪ COCONUT; fuga)* | *+0.0091 [+0.0066, +0.0114]* | +0.0099 [−0.0002, +0.0199] | +0.0192 | +0.0157 | −0.0059 | +0.0263 |
| *gate `cur5` m=2 libre (fuga)* | *+0.0070 [+0.0053, +0.0087]* | +0.0048 | +0.0153 | +0.0239 | −0.0174 | +0.0175 |

## 4. Lectura: qué es sesgo del arnés y qué puede ser real

- **Todo lo que usa COCONUT (`cur5`, lineage, gate `cur5`) es fuga del arnés y no cuenta.** Las verdades de c2/c2p/c3
  son COCONUT por construcción (`casmi/validation.py`: "`in_coconut` is always true for the answer"); aquí sale 0.996–1.000.
  Los +0.007…+0.011 en v3.2 son el valor de esa etiqueta, no del canal. En el LB, "COCONUT primero" ya dio −0.010.
- **`cur4` (sin COCONUT) también está inflado:** las verdades del arnés son estructuras de bibliotecas espectrales
  públicas, y esas estructuras están en ChEBI/PubChemLite (compuestos documentados) mucho más que un candidato medio.
  En c2 popular la verdad es `cur4` el 74.5 % frente al 25.4 % de los top-25; buena parte de esa razón ~3× la crea
  la selección (popular ⇒ documentado), no la química.
- **Donde el sesgo de popularidad está quitado (c2′ = v31:c2p), la bandera no informa:** de los rank 1 equivocados,
  el 18.2 % tiene la verdad curada y el ganador no, y el 19.0 % lo contrario. Ningún reordenamiento `cur4` ni LOTUS
  da un IC > 0 en c2p salvo soft LOTUS λ=0.5 con rank 1 fijo (+0.0024 [+0.0001, +0.0047], en el borde). Es la
  clase más parecida al test (NP poco conocidos) y es la que coincide con el aviso del foro (banderas de BD curada
  que ayudan offline y dañan en el LB).
- **c1 (enveda-np-examples, timsTOF):** la verdad es `cur4` el 100 % y LOTUS el 81.5 %; el rank 1 ya es curado el 97 %,
  así que la ganancia es pequeña (+0.002…+0.005 con IC > 0). Es la señal más creíble a favor, pero es poca.
- **c3** gana mucho (+0.01…+0.03), pero con peso 0.11 y verdades también de biblioteca; no es evidencia fuerte.
- **c2″/c2b (sintéticas enveda-180)** pierden en todo lo que empuja curado; no representan el test, pero entran en v3.2 con 0.06.
- **Hard (curado primero) libre pierde** (−0.016 `cur4`, −0.028 LOTUS): confirma que un orden duro es mala idea.

**Resultados pedidos explícitamente** (mejor opción honesta, soft `cur4`):
- v2h:c2 popular: λ=0.5 libre +0.0085 [+0.0028, +0.0140]; λ=1 fijo +0.0056 [+0.0028, +0.0083]. Positivo, pero es la clase más sesgada a favor.
- v31:c2p: λ=0.5 libre +0.0055 [−0.0014, +0.0124]; λ=1 fijo +0.0027 [−0.0007, +0.0061]. **No significativo.**
- c1 (v31): λ=0.5 libre +0.0032 [+0.0010, +0.0061]; λ=1 fijo +0.0025 [+0.0011, +0.0041].

**Conclusión:** el mejor candidato honesto es soft `cur4` (λ≈0.5 libre o λ≈1 con rank 1 fijo), +0.003/+0.004 en v3.2 con
IC > 0, que no empeora c1 ni c2 popular. Pero la ganancia es del orden del sesgo esperable del arnés y en c2′ es nula, así que
es de esperar que el efecto en el LB esté entre 0 y +0.003, por debajo del ruido (±0.004 por molécula, sd ~0.02 entre submissions).
Si se prueba, mejor como feature del ranker (pertenencia `cur4`, `lotus_refs`) entrenada con validación por identidad, o en
versión con rank 1 fijo (riesgo acotado); no como reordenamiento libre. Ningún uso de COCONUT de este informe es evidencia.
