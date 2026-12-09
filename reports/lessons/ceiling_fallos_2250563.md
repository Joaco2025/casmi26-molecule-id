# Fallos de v31:c2p para leer a mano

Fuente: `/lustre/home/jcastro/casmi26/runs/2250563/oof.parquet`. 40 de 452 moléculas con la verdad en la lista pero no en el primer lugar; 113 de 1000 sin la verdad en la lista exportada.

## v31:1:h5_0065 — verdad en el lugar 131 (bin pop 2.0, tani 0.0)

- verdad `C=C(C)C1CCC2(C)C3CCC(C)C3C12` (C15H24)
- ganador `CC1=CC[C@@H](CC1)C(=C)CCC=C(C)C` (C15H24); misma fórmula: sí; Tanimoto verdad–ganador 0.14
- isómeros por encima: 130, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -0.653 | 1.69 |
| enc_cos | 0.494 | 0.519 |
| enc_tani | 0.163 | 0.172 |
| enc_cos_rel | -0.128 | -0.103 |
| fs_score | nan | 0.252 |
| fs_int | nan | 0.697 |
| fs_peaks | nan | 0.62 |
| fs_excess | nan | 0.651 |
| fs_decoy | nan | 0.00606 |
| pop | 2.08 | 8.3 |
| log_nsid | 2.08 | 4.49 |
| log_npmid | 0 | 3.81 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.245 | 0.228 |
| analog_score | 0.151 | 0.162 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.376 | 0.376 |
| n_same_formula | 2.7e+03 | 2.7e+03 |
| rule_rank | 367 | 23 |

## v31:0:h5_0122 — verdad en el lugar 11 (bin pop 1.0, tani 1.0)

- verdad `CCCCC(O)C1OC(=O)C(C)=C1C(=O)O` (C11H16O5)
- ganador `CCCOCCOCC1=CC=C(O1)C(=O)O` (C11H16O5); misma fórmula: sí; Tanimoto verdad–ganador 0.20
- isómeros por encima: 10, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -0.656 | 1.91 |
| enc_cos | 0.577 | 0.492 |
| enc_tani | 0.177 | 0.147 |
| enc_cos_rel | -0.0733 | -0.159 |
| fs_score | 0.177 | 0.179 |
| fs_int | 0.9 | 0.924 |
| fs_peaks | 0.556 | 0.611 |
| fs_excess | 0.748 | 0.788 |
| fs_decoy | 0 | 0 |
| pop | 1.39 | 1.1 |
| log_nsid | 1.39 | 1.1 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 0 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.22 | 0.5 |
| analog_score | 0.164 | 0.331 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.0105 | -0.0105 |
| n_same_formula | 1.7e+03 | 1.7e+03 |
| rule_rank | 100 | 0 |

## v31:3:h5_0061 — verdad en el lugar 10 (bin pop 2.0, tani 0.0)

- verdad `COc1cc(OC)c2c(c1Cl)OC1(C(=O)C=C(Nc3ccccc3Cc3nn[nH]n3)CC1C)C2=O` (C24H22ClN5O5)
- ganador `CC1=CC2=C(C=C1)C=C(C(=O)N2)C3CC(=O)OC4=C3C5=C(C(=C4)O)C(=O)C(=CO5)C6=CC=C(C=C6)OC` (C29H21NO7); misma fórmula: no; Tanimoto verdad–ganador 0.13
- isómeros por encima: 0, otras fórmulas por encima: 9

| feature | verdad | ganador |
|---|---|---|
| cv | 0.464 | 1.61 |
| enc_cos | 0.476 | 0.542 |
| enc_tani | 0.126 | 0.146 |
| enc_cos_rel | -0.0995 | -0.0337 |
| fs_score | 0.0223 | 0.0101 |
| fs_int | 0.0993 | 0.0703 |
| fs_peaks | 0.141 | 0.125 |
| fs_excess | -0.0223 | 0.0196 |
| fs_decoy | 0.147 | 0.0835 |
| pop | 2.08 | 2.64 |
| log_nsid | 2.08 | 2.64 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | -1.63 | 0.102 |
| n_same_formula | 151 | 47 |
| rule_rank | 681 | 218 |

## v31:3:h5_0093 — verdad en el lugar 45 (bin pop 3.0, tani 0.0)

- verdad `C=C1c2[nH]c3ccccc3c2CC2N3CCC12C(=CC)C3` (C19H20N2)
- ganador `CC=C1C2CC3CN1CCC34C5=CC=CC=C5N=C4C2=C` (C19H20N2); misma fórmula: sí; Tanimoto verdad–ganador 0.26
- isómeros por encima: 44, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -2.62 | 0.359 |
| enc_cos | 0.634 | 0.493 |
| enc_tani | 0.22 | 0.163 |
| enc_cos_rel | -0.0416 | -0.182 |
| fs_score | 0.056 | 0.0453 |
| fs_int | 0.306 | 0.26 |
| fs_peaks | 0.42 | 0.36 |
| fs_excess | 0.37 | 0.315 |
| fs_decoy | 0.00814 | 0.00814 |
| pop | 1.79 | 1.1 |
| log_nsid | 1.1 | 1.1 |
| log_npmid | 0.693 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.426 | 0.567 |
| analog_score | 0.27 | 0.247 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.273 | -0.273 |
| n_same_formula | 3.55e+03 | 3.55e+03 |
| rule_rank | 1 | 5 |

## v31:2:h5_0114 — verdad en el lugar 27 (bin pop 0.0, tani 2.0)

- verdad `C=CC(C)(C)c1c(O)c(CC=C(C)C)c(O)c2c(=O)c3c(O)ccc(O)c3oc12` (C23H24O6)
- ganador `CC(=CCC/C(=C/CC1=C2C(=C(C=C1O)O)C(=O)C3=C(C=CC(=C3O2)O)O)/C)C` (C23H24O6); misma fórmula: sí; Tanimoto verdad–ganador 0.49
- isómeros por encima: 26, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -0.85 | 2.26 |
| enc_cos | 0.704 | 0.763 |
| enc_tani | 0.324 | 0.36 |
| enc_cos_rel | -0.128 | -0.0691 |
| fs_score | 0.165 | 0.215 |
| fs_int | 0.886 | 0.788 |
| fs_peaks | 0.9 | 0.833 |
| fs_excess | 0.849 | 0.754 |
| fs_decoy | 0.046 | 0.0611 |
| pop | 0.693 | 1.39 |
| log_nsid | 0.693 | 1.39 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.607 | 0.788 |
| analog_score | 0.415 | 0.513 |
| is_generated | 0 | 0 |
| mass_err_ppm | -1.1 | -1.1 |
| n_same_formula | 1.18e+03 | 1.18e+03 |
| rule_rank | 17 | 1 |

## v31:1:h5_0082 — verdad en el lugar 4 (bin pop 0.0, tani 1.0)

- verdad `CC1=CC2=C(C(=C(C(=C2C(C)C)O)O)C=NCCC3=CC(=C(C=C3)OC)OC)C(=C1C4=C(C5=C(C=C4C)C(=C(C(=C5C=NCCC6=CC(=C(C=C6)OC)OC)O)O)C(C)C)O)O` (C50H56N2O10)
- ganador `C[C@@H]1[C@H]([C@@H]([C@H]([C@@H](O1)O[C@@H]2[C@H]([C@@H](CO[C@H]2O[C@H]3CC[C@]4(C(C3(C)C)CC[C@@H]5C4=C[C@@H]([C@@]67[C@]5(CC[C@@H]6[C@](OC7=O)(C)[C@H]8CCC(O8)(C)C)C)O)C)OS(=O)(=O)O)O)O)O)O` (C41H64O16S); misma fórmula: no; Tanimoto verdad–ganador 0.06
- isómeros por encima: 0, otras fórmulas por encima: 3

| feature | verdad | ganador |
|---|---|---|
| cv | -3.36 | -0.986 |
| enc_cos | 0.347 | 0.523 |
| enc_tani | 0.0996 | 0.161 |
| enc_cos_rel | -0.239 | -0.0626 |
| fs_score | 0.00323 | 0 |
| fs_int | 0.0519 | 0 |
| fs_peaks | 0.037 | 0 |
| fs_excess | -0.078 | -0.0478 |
| fs_decoy | 0.125 | 0.0478 |
| pop | 2.94 | 1.61 |
| log_nsid | 2.94 | 1.61 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | 3.22 | 0.862 |
| n_same_formula | 14 | 8 |
| rule_rank | 0 | 67 |

## v31:0:h5_0028 — verdad en el lugar 62 (bin pop 1.0, tani 0.0)

- verdad `CC1=CC(=O)c2c(C)ccc3c(C)c(=O)oc-3c21` (C15H12O3)
- ganador `O=C1CC(c2ccccc2)Oc2cc(O)ccc21` (C15H12O3); misma fórmula: sí; Tanimoto verdad–ganador 0.14
- isómeros por encima: 61, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -1.71 | 1.21 |
| enc_cos | 0.421 | 0.5 |
| enc_tani | 0.164 | 0.201 |
| enc_cos_rel | -0.271 | -0.192 |
| fs_score | nan | 0.0822 |
| fs_int | nan | 0.741 |
| fs_peaks | nan | 0.333 |
| fs_excess | nan | 0.544 |
| fs_decoy | nan | 0 |
| pop | 1.61 | 8.81 |
| log_nsid | 1.61 | 5.1 |
| log_npmid | 0 | 3.71 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | 1.33 | 1.33 |
| n_same_formula | 1.98e+03 | 1.98e+03 |
| rule_rank | 1.21e+03 | 2 |

## v31:4:h5_0052 — verdad en el lugar 12 (bin pop 4.0, tani 1.0)

- verdad `CC(C=CC1(O)C(C)(C)CCCC1(C)OC1OC(C)C(O)C(O)C1O)=CC(=O)O` (C21H34O8)
- ganador `CC1=CC(=O)C(O)C(C)C12CCC(C(C)(C)OC1OC(CO)C(O)C(O)C1O)C2` (C21H34O8); misma fórmula: sí; Tanimoto verdad–ganador 0.18
- isómeros por encima: 11, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 0.611 | 1.8 |
| enc_cos | 0.517 | 0.561 |
| enc_tani | 0.163 | 0.18 |
| enc_cos_rel | -0.115 | -0.0721 |
| fs_score | 0.15 | 0.136 |
| fs_int | 0.728 | 0.785 |
| fs_peaks | 0.487 | 0.563 |
| fs_excess | 0.56 | 0.627 |
| fs_decoy | 0.0188 | 0.0317 |
| pop | 2.64 | 0 |
| log_nsid | 1.95 | 0 |
| log_npmid | 0.693 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.139 | 0.136 |
| analog_score | 0.113 | 0.121 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.822 | 0.822 |
| n_same_formula | 185 | 185 |
| rule_rank | 282 | 1.33e+03 |

## v31:4:h5_0061 — verdad en el lugar 9 (bin pop 2.0, tani 0.0)

- verdad `Cn1c2cccc(C(N)=O)c2nc2ccc3c(-c4ccccc4)c(=O)oc(=O)c3c21` (C23H15N3O4)
- ganador `C[S+](CCC(=O)C(=O)[O-])C[C@@H]1[C@H]([C@H]([C@@H](O1)N2C=NC3=C(N=CN=C32)N)O)O` (C15H19N5O6S); misma fórmula: no; Tanimoto verdad–ganador 0.14
- isómeros por encima: 4, otras fórmulas por encima: 4

| feature | verdad | ganador |
|---|---|---|
| cv | -1.89 | 0.991 |
| enc_cos | 0.547 | 0.357 |
| enc_tani | 0.162 | 0.0998 |
| enc_cos_rel | -0.0445 | -0.235 |
| fs_score | 0.0859 | 0.205 |
| fs_int | 0.597 | 0.619 |
| fs_peaks | 0.528 | 0.574 |
| fs_excess | 0.306 | 0.312 |
| fs_decoy | 0.267 | 0.296 |
| pop | 2.3 | 2.94 |
| log_nsid | 2.3 | 2.94 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.246 | 0.108 |
| analog_score | 0.138 | 0.0888 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.0504 | -1.69 |
| n_same_formula | 261 | 96 |
| rule_rank | 291 | 6.24e+03 |

## v31:0:h5_0160 — verdad en el lugar 2 (bin pop 2.0, tani 2.0)

- verdad `CCCCCCCCCCCCOC1OC(C)C(OC2OC(C)C(OC(C)=O)C(OC3OC(C)C(OC(C)=O)C(OC4OC(C)C(OC(C)=O)C(OC(C)=O)C4O)C3OC(C)=O)C2O)C(O)C1O` (C46H76O22)
- ganador `CCCCCCCCCCCCO[C@H]1[C@@H]([C@@H]([C@H]([C@@H](O1)C)O[C@H]2[C@@H]([C@@H]([C@H]([C@@H](O2)C)OC(=O)C)O[C@H]3[C@@H]([C@@H]([C@H]([C@@H](O3)C)OC(=O)C)O[C@H]4[C@@H]([C@@H]([C@H]([C@@H](O4)C)OC(=O)C)O)OC(=O)C)OC(=O)C)O)O)O` (C46H76O22); misma fórmula: sí; Tanimoto verdad–ganador 0.92
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.45 | 2.5 |
| enc_cos | 0.584 | 0.581 |
| enc_tani | 0.263 | 0.262 |
| enc_cos_rel | -0.0647 | -0.0682 |
| fs_score | 0.108 | 0.107 |
| fs_int | 0.429 | 0.42 |
| fs_peaks | 0.542 | 0.5 |
| fs_excess | 0.495 | 0.47 |
| fs_decoy | 0.00944 | 0.00944 |
| pop | 1.61 | 3.4 |
| log_nsid | 1.61 | 2.3 |
| log_npmid | 0 | 1.1 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.425 | 0.432 |
| analog_score | 0.279 | 0.273 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.547 | 0.547 |
| n_same_formula | 13 | 13 |
| rule_rank | 2 | 0 |

## v31:4:h5_0037 — verdad en el lugar 12 (bin pop 1.0, tani 0.0)

- verdad `C=C(C)C=CC1C(=C)C(=O)OC1CC(C)=CC=O` (C15H18O3)
- ganador `C=C1C(=O)OC2CC(C)C(C=CC(C)=O)=CCC12` (C15H18O3); misma fórmula: sí; Tanimoto verdad–ganador 0.28
- isómeros por encima: 10, otras fórmulas por encima: 1

| feature | verdad | ganador |
|---|---|---|
| cv | -1.35 | 0.715 |
| enc_cos | 0.478 | 0.567 |
| enc_tani | 0.147 | 0.179 |
| enc_cos_rel | -0.166 | -0.0768 |
| fs_score | 0.0555 | 0.0518 |
| fs_int | 0.148 | 0.164 |
| fs_peaks | 0.22 | 0.24 |
| fs_excess | -0.0136 | 0.0317 |
| fs_decoy | 0.204 | 0.178 |
| pop | 1.39 | 8.72 |
| log_nsid | 1.39 | 4.51 |
| log_npmid | 0 | 4.2 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.296 | 0.233 |
| analog_score | 0.224 | 0.182 |
| is_generated | 0 | 0 |
| mass_err_ppm | 7.6 | 7.6 |
| n_same_formula | 6.18e+03 | 6.18e+03 |
| rule_rank | 18 | 3 |

## v31:1:h5_0152 — verdad en el lugar 2 (bin pop 5.0, tani 1.0)

- verdad `COc1ccc(C(O)=Nc2ccccc2C(=O)OCC(=O)c2ccc(Cl)cc2)cc1OC` (C24H20ClNO6)
- ganador `COC1=C(C=C(C=C1)C(=O)NC2=CC=C(C=C2)C(=O)OCC(=O)C3=CC=C(C=C3)Cl)OC` (C24H20ClNO6); misma fórmula: sí; Tanimoto verdad–ganador 0.56
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 2.27 | 2.72 |
| enc_cos | 0.686 | 0.695 |
| enc_tani | 0.232 | 0.235 |
| enc_cos_rel | -0.0141 | -0.00556 |
| fs_score | 0.164 | 0.204 |
| fs_int | 0.745 | 0.761 |
| fs_peaks | 0.536 | 0.56 |
| fs_excess | 0.571 | 0.594 |
| fs_decoy | 0.0684 | 0.0671 |
| pop | 3.26 | 2.48 |
| log_nsid | 3.26 | 1.79 |
| log_npmid | 0 | 0.693 |
| in_coconut | 1 | 0 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.362 | 0.375 |
| analog_score | 0.256 | 0.266 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.361 | 0.361 |
| n_same_formula | 271 | 271 |
| rule_rank | 2 | 0 |

## v31:4:h5_0189 — verdad en el lugar 4 (bin pop 6.0, tani 1.0)

- verdad `CC(NC(=O)C1(c2ccccc2)CCCC1)C1COc2ccccc2O1` (C22H25NO3)
- ganador `C1CCC(C1)(C2=CC=CC=C2)C(=O)OCC(=O)NCCC3=CC=CC=C3` (C22H25NO3); misma fórmula: sí; Tanimoto verdad–ganador 0.32
- isómeros por encima: 3, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 0.411 | 1.83 |
| enc_cos | 0.667 | 0.713 |
| enc_tani | 0.302 | 0.331 |
| enc_cos_rel | -0.0467 | 0 |
| fs_score | 0.211 | 0.286 |
| fs_int | 0.966 | 0.952 |
| fs_peaks | 0.677 | 0.59 |
| fs_excess | 0.797 | 0.758 |
| fs_decoy | 0.0589 | 0.0498 |
| pop | 3.83 | 1.39 |
| log_nsid | 3.83 | 1.39 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 0 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.364 | 0.385 |
| analog_score | 0.231 | 0.268 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.056 | 0.056 |
| n_same_formula | 4.9e+03 | 4.9e+03 |
| rule_rank | 108 | 60 |

## v31:1:h5_0173 — verdad en el lugar 30 (bin pop 4.0, tani 2.0)

- verdad `CC1OC(OC2CCC3(C)C(CCC4(C)C3C=CC35OCC6(CCC(C)(C)CC63)CCC45C)C2(C)CO)C(OC2OC(CO)C(O)C(O)C2O)C(O)C1OC1OC(CO)C(O)C(O)C1O` (C48H78O17)
- ganador `C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)O[C@H]2[C@@H]([C@H]([C@@H](O[C@@H]2O[C@@H]3[C@H]([C@@H]([C@H](O[C@H]3OC4CCC5(C(C4(C)C)CCC6(C5CC=C7[C@]6(CCC8(C7CC(CC8)(C)C)C(=O)O)C)C)C)CO)O)O)CO)O)O)O)O)O` (C48H78O17); misma fórmula: sí; Tanimoto verdad–ganador 0.45
- isómeros por encima: 29, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -1.62 | 1.91 |
| enc_cos | 0.741 | 0.846 |
| enc_tani | 0.417 | 0.506 |
| enc_cos_rel | -0.12 | -0.0155 |
| fs_score | nan | 0.21 |
| fs_int | nan | 0.741 |
| fs_peaks | nan | 0.604 |
| fs_excess | nan | 0.625 |
| fs_decoy | nan | 0.0383 |
| pop | 3.22 | 2.94 |
| log_nsid | 1.61 | 2.94 |
| log_npmid | 1.61 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.491 | 0.734 |
| analog_score | 0.382 | 0.537 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.0248 | -0.0248 |
| n_same_formula | 61 | 61 |
| rule_rank | 38 | 3 |

## v31:3:h5_0171 — verdad en el lugar 4 (bin pop 4.0, tani 2.0)

- verdad `COc1cc(OC)c(-c2coc3cc(OC4OC(CO)C(O)C(O)C4O)c(OC)c(O)c3c2=O)cc1O` (C24H26O13)
- ganador `COc1cc(-c2coc3cc(OC4OC(CO)C(O)C(O)C4O)c(OC)c(O)c3c2=O)cc(O)c1OC` (C24H26O13); misma fórmula: sí; Tanimoto verdad–ganador 0.77
- isómeros por encima: 3, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 0.201 | 4.01 |
| enc_cos | 0.831 | 0.856 |
| enc_tani | 0.529 | 0.554 |
| enc_cos_rel | -0.0812 | -0.0562 |
| fs_score | 0.436 | 0.436 |
| fs_int | 0.828 | 0.828 |
| fs_peaks | 0.796 | 0.796 |
| fs_excess | 0.677 | 0.677 |
| fs_decoy | 0.143 | 0.143 |
| pop | 2.56 | 7.24 |
| log_nsid | 2.56 | 4.93 |
| log_npmid | 0 | 2.3 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0.902 |
| nb_tani_max | 0.769 | 1 |
| analog_score | 0.435 | 0.521 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.205 | -0.205 |
| n_same_formula | 71 | 71 |
| rule_rank | 18 | 1 |

## v31:0:h5_0046 — verdad en el lugar 7 (bin pop 4.0, tani 1.0)

- verdad `COc1cccc(C(O)=NCCc2c(C)[nH]c3ccccc23)c1` (C19H20N2O2)
- ganador `CC1=CC2=C(C=C1)NC=C2CCNC(=O)C3=CC=C(C=C3)OC` (C19H20N2O2); misma fórmula: sí; Tanimoto verdad–ganador 0.25
- isómeros por encima: 6, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 0.0659 | 0.682 |
| enc_cos | 0.715 | 0.669 |
| enc_tani | 0.254 | 0.234 |
| enc_cos_rel | -0.0346 | -0.0808 |
| fs_score | 0.214 | 0.223 |
| fs_int | 0.545 | 0.545 |
| fs_peaks | 0.237 | 0.237 |
| fs_excess | 0.373 | 0.381 |
| fs_decoy | 0.0306 | 0.0232 |
| pop | 3.14 | 2.71 |
| log_nsid | 3.14 | 2.71 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.29 | 0.348 |
| analog_score | 0.29 | 0.348 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.977 | -0.977 |
| n_same_formula | 1.02e+04 | 1.02e+04 |
| rule_rank | 170 | 51 |

## v31:1:h5_0056 — verdad en el lugar 6 (bin pop 2.0, tani 0.0)

- verdad `C[N+](C)(C)CCc1ccc([O-])cc1` (C11H17NO)
- ganador `CN(C)CCC1=CC=C(C=C1)OC` (C11H17NO); misma fórmula: sí; Tanimoto verdad–ganador 0.26
- isómeros por encima: 5, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -1.27 | 0.198 |
| enc_cos | 0.514 | 0.663 |
| enc_tani | 0.229 | 0.317 |
| enc_cos_rel | -0.2 | -0.05 |
| fs_score | 0.106 | 0.0939 |
| fs_int | 0.53 | 0.53 |
| fs_peaks | 0.118 | 0.118 |
| fs_excess | 0.287 | 0.287 |
| fs_decoy | 0 | 0 |
| pop | 2.08 | 6.01 |
| log_nsid | 2.08 | 4.91 |
| log_npmid | 0 | 1.1 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.25 | 0.237 |
| analog_score | 0.113 | 0.101 |
| is_generated | 0 | 0 |
| mass_err_ppm | -3.96 | -3.96 |
| n_same_formula | 9.18e+03 | 9.18e+03 |
| rule_rank | 2.62e+03 | 872 |

## v31:0:h5_0002 — verdad en el lugar 2 (bin pop 0.0, tani 0.0)

- verdad `CC1=CC(=C2C(=C1C3=CC(=CC(=O)O3)O)C=CC=C2O)O` (C16H12O5)
- ganador `COc1cc(O)c2c(=O)c(-c3ccc(O)cc3)coc2c1` (C16H12O5); misma fórmula: sí; Tanimoto verdad–ganador 0.23
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.12 | 1.21 |
| enc_cos | 0.63 | 0.703 |
| enc_tani | 0.24 | 0.275 |
| enc_cos_rel | -0.105 | -0.0313 |
| fs_score | 0.124 | 0.0731 |
| fs_int | 0.647 | 0.296 |
| fs_peaks | 0.511 | 0.314 |
| fs_excess | 0.538 | 0.279 |
| fs_decoy | 0.0674 | 0.0274 |
| pop | 3.91 | 9.73 |
| log_nsid | 3.22 | 5.21 |
| log_npmid | 0.693 | 4.52 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0.566 |
| nb_tani_max | 0.308 | 0.439 |
| analog_score | 0.151 | 0.141 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.882 | -0.882 |
| n_same_formula | 1.26e+03 | 1.26e+03 |
| rule_rank | 69 | 7 |

## v31:0:h5_0025 — verdad en el lugar 30 (bin pop 0.0, tani 0.0)

- verdad `CC(=O)C1=C(C)NC(C)CC1=O` (C9H13NO2)
- ganador `CNCC(O)c1cccc(O)c1` (C9H13NO2); misma fórmula: sí; Tanimoto verdad–ganador 0.08
- isómeros por encima: 29, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -2.03 | 0.827 |
| enc_cos | 0.426 | 0.613 |
| enc_tani | 0.124 | 0.189 |
| enc_cos_rel | -0.211 | -0.0243 |
| fs_score | 0.161 | 0.159 |
| fs_int | 0.796 | 0.881 |
| fs_peaks | 0.591 | 0.688 |
| fs_excess | 0.66 | 0.765 |
| fs_decoy | 0 | 0 |
| pop | 0 | 16.5 |
| log_nsid | 0 | 6.72 |
| log_npmid | 0 | 9.74 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0.728 |
| nb_tani_max | 0.2 | 0.308 |
| analog_score | 0.137 | 0.145 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.128 | -0.128 |
| n_same_formula | 6.94e+03 | 6.94e+03 |
| rule_rank | 2.48e+03 | 0 |

## v31:2:h5_0150 — verdad en el lugar 6 (bin pop 5.0, tani 0.0)

- verdad `CCCC1CC(C)(c2csc(Nc3ccc(C)cc3)n2)OC1=O` (C18H22N2O2S)
- ganador `CCC1=CN=C(C=C1)C(C2=CC(=CS2)C)N3CCCC3C(=O)O` (C18H22N2O2S); misma fórmula: sí; Tanimoto verdad–ganador 0.19
- isómeros por encima: 5, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 0.439 | 2.55 |
| enc_cos | 0.515 | 0.556 |
| enc_tani | 0.146 | 0.159 |
| enc_cos_rel | -0.0882 | -0.0462 |
| fs_score | 0.164 | 0.274 |
| fs_int | 0.792 | 0.863 |
| fs_peaks | 0.694 | 0.75 |
| fs_excess | 0.711 | 0.783 |
| fs_decoy | 0.0137 | 0.0137 |
| pop | 3.64 | 1.61 |
| log_nsid | 3.64 | 1.61 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 0 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.17 | 0.213 |
| analog_score | 0.116 | 0.122 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.0759 | -0.0754 |
| n_same_formula | 5.84e+03 | 5.84e+03 |
| rule_rank | 971 | 3.07e+03 |

## v31:4:h5_0008 — verdad en el lugar 7 (bin pop 0.0, tani 0.0)

- verdad `COC(=O)C1=C2CCC3=C2C2(C1)C1(C)CCC4C(C)CN(CC1CC3)C42O` (C23H31NO3)
- ganador `C#CC1(OC(C)=O)CCC2C3CCC4=CC(=NO)CCC4C3CCC21CC` (C23H31NO3); misma fórmula: sí; Tanimoto verdad–ganador 0.16
- isómeros por encima: 6, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -0.0378 | 4.62 |
| enc_cos | 0.443 | 0.438 |
| enc_tani | 0.12 | 0.118 |
| enc_cos_rel | -0.128 | -0.133 |
| fs_score | 0.143 | 0.195 |
| fs_int | 0.443 | 0.519 |
| fs_peaks | 0.207 | 0.321 |
| fs_excess | 0.252 | 0.33 |
| fs_decoy | 0.0645 | 0.0771 |
| pop | 1.1 | 10.5 |
| log_nsid | 1.1 | 5.09 |
| log_npmid | 0 | 5.38 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0.483 |
| nb_tani_max | 0.153 | 0.139 |
| analog_score | 0.133 | 0.125 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.894 | -0.894 |
| n_same_formula | 2.55e+03 | 2.55e+03 |
| rule_rank | 610 | 0 |

## v31:2:h5_0016 — verdad en el lugar 2 (bin pop 0.0, tani 0.0)

- verdad `C=Cc1ncc(OC)c2c1[nH]c1ccccc12` (C14H12N2O)
- ganador `CC(=O)Cc1nccc2c1[nH]c1ccccc12` (C14H12N2O); misma fórmula: sí; Tanimoto verdad–ganador 0.31
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -0.364 | 0.744 |
| enc_cos | 0.596 | 0.534 |
| enc_tani | 0.215 | 0.189 |
| enc_cos_rel | -0.0971 | -0.16 |
| fs_score | 0.129 | 0.181 |
| fs_int | 0.732 | 0.91 |
| fs_peaks | 0.515 | 0.667 |
| fs_excess | 0.584 | 0.721 |
| fs_decoy | 0.0631 | 0.069 |
| pop | 7.05 | nan |
| log_nsid | 4.41 | nan |
| log_npmid | 2.64 | nan |
| in_coconut | 1 | nan |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.362 | 0.667 |
| analog_score | 0.26 | 0.282 |
| is_generated | 0 | 1 |
| mass_err_ppm | -3.4 | -3.4 |
| n_same_formula | 4.31e+03 | 4.31e+03 |
| rule_rank | 4 | 801 |

## v31:4:h5_0119 — verdad en el lugar 3 (bin pop 0.0, tani 2.0)

- verdad `CCC=CCC=CCC=CCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCCCC)OC(=O)CCCCCCCCCCCCCCC` (C51H92O6)
- ganador `CCCCCCCCCCCCCCCC(=O)OC[C@@H](COC(=O)CCCCCCC/C=C\C/C=C\C/C=C\CC)OC(=O)CCCCCCCCCCCCC` (C51H92O6); misma fórmula: sí; Tanimoto verdad–ganador 1.00
- isómeros por encima: 2, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.77 | 1.86 |
| enc_cos | 0.736 | 0.736 |
| enc_tani | 0.256 | 0.256 |
| enc_cos_rel | 0 | 0 |
| fs_score | 0.237 | 0.237 |
| fs_int | 0.703 | 0.703 |
| fs_peaks | 0.415 | 0.415 |
| fs_excess | 0.223 | 0.244 |
| fs_decoy | 0.32 | 0.299 |
| pop | 1.1 | 1.39 |
| log_nsid | 1.1 | 1.39 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.846 | 0.846 |
| analog_score | 0.824 | 0.824 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.0208 | 0.0208 |
| n_same_formula | 294 | 294 |
| rule_rank | 219 | 197 |

## v31:1:h5_0045 — verdad en el lugar 2 (bin pop 4.0, tani 1.0)

- verdad `Cc1[nH]c2ccccc2c1CCNC(=N)O` (C12H15N3O)
- ganador `C[C@H](CC1=CNC2=CC=CC=C21)NC(=O)N` (C12H15N3O); misma fórmula: sí; Tanimoto verdad–ganador 0.25
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 2.77 | 2.9 |
| enc_cos | 0.641 | 0.7 |
| enc_tani | 0.199 | 0.221 |
| enc_cos_rel | -0.0931 | -0.0339 |
| fs_score | 0.246 | 0.251 |
| fs_int | 0.51 | 0.51 |
| fs_peaks | 0.338 | 0.338 |
| fs_excess | 0.425 | 0.425 |
| fs_decoy | 0.00661 | 0.00661 |
| pop | 3 | 6.22 |
| log_nsid | 3 | 3.74 |
| log_npmid | 0 | 2.48 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.596 | 0.323 |
| analog_score | 0.279 | 0.24 |
| is_generated | 0 | 0 |
| mass_err_ppm | -1.23 | -1.23 |
| n_same_formula | 1.53e+04 | 1.53e+04 |
| rule_rank | 4 | 5 |

## v31:3:h5_0060 — verdad en el lugar 20 (bin pop 2.0, tani 0.0)

- verdad `N=C1NC(=O)C(C2CCNC(=O)c3[nH]c(Br)cc32)N1` (C11H12BrN5O2)
- ganador `C1=C(NC=C1Br)C(=O)NCCC(=O)C2=CN=C(N2)N` (C11H12BrN5O2); misma fórmula: sí; Tanimoto verdad–ganador 0.12
- isómeros por encima: 19, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -3.16 | 3.47 |
| enc_cos | 0.317 | 0.517 |
| enc_tani | 0.113 | 0.198 |
| enc_cos_rel | -0.32 | -0.121 |
| fs_score | 0.171 | 0.367 |
| fs_int | 0.879 | 0.948 |
| fs_peaks | 0.545 | 0.727 |
| fs_excess | 0.644 | 0.819 |
| fs_decoy | 0.0649 | 0.0301 |
| pop | 1.79 | 1.39 |
| log_nsid | 1.79 | 1.39 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 0 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.133 | 0.585 |
| analog_score | 0.0898 | 0.202 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.884 | -0.874 |
| n_same_formula | 530 | 530 |
| rule_rank | 2.42e+03 | 0 |

## v31:4:h5_0056 — verdad en el lugar 2 (bin pop 2.0, tani 0.0)

- verdad `COc1cc(N(C(C)=O)C2OC(COC(C)=O)C(OC(C)=O)C(OC(C)=O)C2OC(C)=O)c(OC)c2c(C)cc(C)nc12` (C29H36N2O12)
- ganador `CC(=O)OCC1C(C(C(C(O1)OC(=O)C)NC(=O)CCCCCCN2C(=O)C3=CC=CC=C3C2=O)OC(=O)C)OC(=O)C` (C29H36N2O12); misma fórmula: sí; Tanimoto verdad–ganador 0.27
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.85 | 2.12 |
| enc_cos | 0.581 | 0.606 |
| enc_tani | 0.181 | 0.19 |
| enc_cos_rel | -0.0539 | -0.029 |
| fs_score | 0.192 | 0.189 |
| fs_int | 0.764 | 0.906 |
| fs_peaks | 0.769 | 0.788 |
| fs_excess | 0.509 | 0.603 |
| fs_decoy | 0.257 | 0.241 |
| pop | 1.95 | 2.4 |
| log_nsid | 1.95 | 2.4 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.121 | 0.121 |
| n_same_formula | 27 | 27 |
| rule_rank | 261 | 61 |

## v31:3:h5_0163 — verdad en el lugar 20 (bin pop 2.0, tani 2.0)

- verdad `COc1ccc(C=C2Oc3c(ccc4c3C(c3ccc(O)cc3)CC(=O)O4)C2=O)c(OC)c1OC` (C27H22O8)
- ganador `COC1=CC=C(C=C1)C2=COC3=C(C2=O)C(=CC4=C3C(CC(=O)O4)C5=CC(=C(C=C5)OC)OC)O` (C27H22O8); misma fórmula: sí; Tanimoto verdad–ganador 0.37
- isómeros por encima: 19, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.21 | 2.37 |
| enc_cos | 0.524 | 0.576 |
| enc_tani | 0.138 | 0.154 |
| enc_cos_rel | -0.0606 | -0.00815 |
| fs_score | 0.0431 | 0.0533 |
| fs_int | 0.114 | 0.281 |
| fs_peaks | 0.0833 | 0.25 |
| fs_excess | 0.0497 | 0.266 |
| fs_decoy | 0.0497 | 0 |
| pop | 2.08 | 2.4 |
| log_nsid | 2.08 | 2.4 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.599 | -0.599 |
| n_same_formula | 156 | 156 |
| rule_rank | 936 | 557 |

## v31:2:h5_0087 — verdad en el lugar 6 (bin pop 0.0, tani 1.0)

- verdad `CC(C)=CCc1ccc(O)c2c(=O)c3c(O)ccc(O)c3oc12` (C18H16O5)
- ganador `CC(=CCC1=C(C=CC2=C1C(=O)C3=C(C=CC(=C3O2)O)O)O)C` (C18H16O5); misma fórmula: sí; Tanimoto verdad–ganador 0.67
- isómeros por encima: 5, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 0.67 | 2.53 |
| enc_cos | 0.58 | 0.62 |
| enc_tani | 0.245 | 0.268 |
| enc_cos_rel | -0.137 | -0.0968 |
| fs_score | 0.23 | 0.23 |
| fs_int | 0.952 | 0.952 |
| fs_peaks | 0.935 | 0.935 |
| fs_excess | 0.905 | 0.905 |
| fs_decoy | 0.0383 | 0.0383 |
| pop | 0.693 | 1.95 |
| log_nsid | 0.693 | 1.95 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.69 | 0.698 |
| analog_score | 0.437 | 0.455 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.159 | 0.159 |
| n_same_formula | 2.07e+03 | 2.07e+03 |
| rule_rank | 2 | 0 |

## v31:2:h5_0099 — verdad en el lugar 51 (bin pop 3.0, tani 0.0)

- verdad `COc1cc2c(cc1OC)C(C(=O)c1ccc3c(c1O)C=CC(C)(C)O3)CCO2` (C23H24O6)
- ganador `C=C1C(=O)O[C@@H]2C=C(C)C[C@H](O)/C=C(/C)C[C@@H](OC(=O)[C@@H](CO)[C@H](C)S)[C@@H]12` (C20H28O6S); misma fórmula: no; Tanimoto verdad–ganador 0.12
- isómeros por encima: 29, otras fórmulas por encima: 21

| feature | verdad | ganador |
|---|---|---|
| cv | -3.74 | -0.0241 |
| enc_cos | 0.533 | 0.414 |
| enc_tani | 0.192 | 0.143 |
| enc_cos_rel | -0.109 | -0.228 |
| fs_score | 0.0713 | 0.0781 |
| fs_int | 0.516 | 0.485 |
| fs_peaks | 0.405 | 0.381 |
| fs_excess | 0.446 | 0.375 |
| fs_decoy | 0.0096 | 0.0511 |
| pop | 2.48 | 0 |
| log_nsid | 1.79 | 0 |
| log_npmid | 0.693 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.109 | 0.259 |
| analog_score | 0.109 | 0.259 |
| is_generated | 0 | 0 |
| mass_err_ppm | -8.67 | -0.163 |
| n_same_formula | 1.18e+03 | 87 |
| rule_rank | 1.63e+03 | 3 |

## v31:2:h5_0072 — verdad en el lugar 2 (bin pop 4.0, tani 0.0)

- verdad `CCOc1ccc2ccccc2c1C=NN=C(O)COc1cc(C)ccc1C(C)C` (C25H28N2O3)
- ganador `CCOC1=C(C2=CC=CC=C2C=C1)/C=N/NC(=O)COC3=CC(=C(C=C3)C(C)C)C` (C25H28N2O3); misma fórmula: sí; Tanimoto verdad–ganador 0.51
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.38 | 1.81 |
| enc_cos | 0.564 | 0.637 |
| enc_tani | 0.169 | 0.194 |
| enc_cos_rel | -0.078 | -0.00496 |
| fs_score | 0.222 | 0.252 |
| fs_int | 0.785 | 0.785 |
| fs_peaks | 0.57 | 0.57 |
| fs_excess | 0.614 | 0.618 |
| fs_decoy | 0.0622 | 0.0585 |
| pop | 2.56 | 1.61 |
| log_nsid | 2.56 | 1.61 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 0 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.597 | 0.597 |
| n_same_formula | 4.56e+03 | 4.56e+03 |
| rule_rank | 398 | 2.66e+03 |

## v31:4:h5_0185 — verdad en el lugar 9 (bin pop 7.0, tani 0.0)

- verdad `CCn1c(C(=O)N(C2CC2)C2CC2)cc2c3c(ncn3C)c(Nc3cc(C)n(C)n3)nc21` (C23H28N8O)
- ganador `CCCCCCCCCC(=O)OCCOC(=O)COCCOC(=O)CCCC(=O)O` (C21H36O9); misma fórmula: no; Tanimoto verdad–ganador 0.07
- isómeros por encima: 0, otras fórmulas por encima: 8

| feature | verdad | ganador |
|---|---|---|
| cv | -2.12 | -1.17 |
| enc_cos | 0.45 | 0.4 |
| enc_tani | 0.116 | 0.0995 |
| enc_cos_rel | -0.13 | -0.181 |
| fs_score | 0.0699 | 0.127 |
| fs_int | 0.385 | 0.586 |
| fs_peaks | 0.339 | 0.496 |
| fs_excess | 0.268 | 0.502 |
| fs_decoy | 0.0985 | 0.0472 |
| pop | 8.18 | nan |
| log_nsid | 4.88 | nan |
| log_npmid | 3.3 | nan |
| in_coconut | 1 | nan |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.118 | 0.588 |
| analog_score | 0.0885 | 0.224 |
| is_generated | 0 | 1 |
| mass_err_ppm | 6.54 | 0.356 |
| n_same_formula | 824 | 109 |
| rule_rank | 16 | 800 |

## v31:4:h5_0031 — verdad en el lugar 86 (bin pop 1.0, tani 0.0)

- verdad `CC1CC(O)c2c(O)cccc2C1=O` (C11H12O3)
- ganador `CCOC(=O)CC(=O)C1=CC=CC=C1` (C11H12O3); misma fórmula: sí; Tanimoto verdad–ganador 0.14
- isómeros por encima: 85, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -1.62 | 1.48 |
| enc_cos | 0.491 | 0.556 |
| enc_tani | 0.137 | 0.159 |
| enc_cos_rel | -0.164 | -0.0987 |
| fs_score | nan | 0.0186 |
| fs_int | nan | 0.0775 |
| fs_peaks | nan | 0.1 |
| fs_excess | nan | 0.0048 |
| fs_decoy | nan | 0.0883 |
| pop | 2.08 | 9.02 |
| log_nsid | 2.08 | 6.02 |
| log_npmid | 0 | 3 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.203 | 0.237 |
| analog_score | 0.121 | 0.123 |
| is_generated | 0 | 0 |
| mass_err_ppm | -1.03 | -1.03 |
| n_same_formula | 5.25e+03 | 5.25e+03 |
| rule_rank | 1.3e+03 | 4 |

## v31:3:h5_0058 — verdad en el lugar 96 (bin pop 2.0, tani 0.0)

- verdad `CCCC1CCC2C(CCC(O)C2C)N1` (C13H25NO)
- ganador `CCCCC=CCCCCCNC(C)=O` (C13H25NO); misma fórmula: sí; Tanimoto verdad–ganador 0.10
- isómeros por encima: 95, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | -4.8 | 2.35 |
| enc_cos | 0.297 | 0.789 |
| enc_tani | 0.111 | 0.365 |
| enc_cos_rel | -0.507 | -0.0148 |
| fs_score | nan | 0.414 |
| fs_int | nan | 1 |
| fs_peaks | nan | 1 |
| fs_excess | nan | 1 |
| fs_decoy | nan | 0 |
| pop | 1.39 | nan |
| log_nsid | 1.39 | nan |
| log_npmid | 0 | nan |
| in_coconut | 1 | nan |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.235 | 0.615 |
| analog_score | 0.119 | 0.302 |
| is_generated | 0 | 1 |
| mass_err_ppm | -0.519 | -0.519 |
| n_same_formula | 1.1e+04 | 1.1e+04 |
| rule_rank | 2.74e+03 | 800 |

## v31:0:h5_0073 — verdad en el lugar 4 (bin pop 4.0, tani 0.0)

- verdad `CCOc1ccc2oc(-c3ccccc3)c(C(=O)Oc3ccc4c(c3)OC(=Cc3cc(OC)c(OC)c(OC)c3)C4=O)c2c1` (C35H28O9)
- ganador `COC1=CC=CC(=C1OCCC2=CC3=C(C=C2)OCC3)C4CC(=O)OC5=C(C(=C6C(=O)C=C(OC6=C45)C7=CC=CC=C7)O)O` (C35H28O9); misma fórmula: sí; Tanimoto verdad–ganador 0.21
- isómeros por encima: 3, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 0.0836 | 2.83 |
| enc_cos | 0.471 | 0.531 |
| enc_tani | 0.126 | 0.144 |
| enc_cos_rel | -0.0667 | -0.00638 |
| fs_score | 0.0367 | 0.142 |
| fs_int | 0.492 | 0.492 |
| fs_peaks | 0.375 | 0.375 |
| fs_excess | 0.462 | 0.462 |
| fs_decoy | 0 | 0 |
| pop | 2.64 | 2.3 |
| log_nsid | 2.64 | 2.3 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | 1.03 | 1.03 |
| n_same_formula | 32 | 32 |
| rule_rank | 33 | 94 |

## v31:2:h5_0116 — verdad en el lugar 2 (bin pop 0.0, tani 2.0)

- verdad `CC(C)CCCCCCCCC(=O)N1CCCC1c1cccnc1` (C21H34N2O)
- ganador `CCCCCCCCCCCC(=O)N1CCCC1C2=CN=CC=C2` (C21H34N2O); misma fórmula: sí; Tanimoto verdad–ganador 0.78
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.57 | 2.02 |
| enc_cos | 0.697 | 0.709 |
| enc_tani | 0.28 | 0.287 |
| enc_cos_rel | -0.0124 | 0 |
| fs_score | 0.258 | 0.258 |
| fs_int | 0.873 | 0.873 |
| fs_peaks | 0.571 | 0.571 |
| fs_excess | 0.699 | 0.699 |
| fs_decoy | 0.0167 | 0.0167 |
| pop | 0.693 | 0.693 |
| log_nsid | 0.693 | 0.693 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.229 | 0.239 |
| analog_score | 0.157 | 0.164 |
| is_generated | 0 | 0 |
| mass_err_ppm | -1.85 | -1.85 |
| n_same_formula | 997 | 997 |
| rule_rank | 68 | 36 |

## v31:2:h5_0125 — verdad en el lugar 2 (bin pop 1.0, tani 1.0)

- verdad `CC1CC=C2C(CCC(O)C2(C)C)C1(C)Cc1c[nH]c2ccccc12` (C23H31NO)
- ganador `CC1(C2CCC(=C)C(C2(CCC1O)C)CC3=CNC4=CC=CC=C43)C` (C23H31NO); misma fórmula: sí; Tanimoto verdad–ganador 0.39
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.18 | 1.74 |
| enc_cos | 0.516 | 0.554 |
| enc_tani | 0.164 | 0.178 |
| enc_cos_rel | -0.0814 | -0.0426 |
| fs_score | 0.126 | 0.145 |
| fs_int | 0.727 | 0.753 |
| fs_peaks | 0.489 | 0.578 |
| fs_excess | 0.562 | 0.623 |
| fs_decoy | 0 | 0 |
| pop | 1.39 | 1.1 |
| log_nsid | 1.39 | 1.1 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.627 | 0.726 |
| analog_score | 0.264 | 0.283 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.473 | -0.473 |
| n_same_formula | 1.34e+03 | 1.34e+03 |
| rule_rank | 2 | 1 |

## v31:2:h5_0199 — verdad en el lugar 2 (bin pop 6.0, tani 2.0)

- verdad `CCCCCC(O)CC(O)CC(=O)OC(CCCCC)CC(O)CC(=O)OC(CCCCC)CC(O)CC(=O)O` (C30H56O10)
- ganador `CCCCCCC(O)CC(O)CC(=O)OC(CCCC)CC(O)CC(=O)OC(CCCCC)CC(O)CC(=O)O` (C30H56O10); misma fórmula: sí; Tanimoto verdad–ganador 0.95
- isómeros por encima: 1, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 4 | 4.98 |
| enc_cos | 0.872 | 0.87 |
| enc_tani | 0.569 | 0.568 |
| enc_cos_rel | 0 | -0.00143 |
| fs_score | 0.175 | 0.176 |
| fs_int | 0.57 | 0.573 |
| fs_peaks | 0.304 | 0.313 |
| fs_excess | 0.425 | 0.432 |
| fs_decoy | 0.0192 | 0.0192 |
| pop | 3.74 | nan |
| log_nsid | 3.04 | nan |
| log_npmid | 0.693 | nan |
| in_coconut | 1 | nan |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.646 | 0.62 |
| analog_score | 0.318 | 0.306 |
| is_generated | 0 | 1 |
| mass_err_ppm | 0.125 | 0.125 |
| n_same_formula | 34 | 34 |
| rule_rank | 0 | 484 |

## v31:2:h5_0063 — verdad en el lugar 11 (bin pop 2.0, tani 0.0)

- verdad `CNC(C(O)=NC(C(O)=NC(C(=O)N(C)C(C(O)=NCCc1c[nH]c2ccccc12)C(C)C)C(C)C)C(C)C)C(C)C` (C32H52N6O4)
- ganador `CCCCCCCCCCCCCC(=O)OC1CCC(C(=O)NC1)NC(=O)C(C(C(C(C=CC(C)C)O)O)O)OC` (C31H56N2O8); misma fórmula: no; Tanimoto verdad–ganador 0.10
- isómeros por encima: 0, otras fórmulas por encima: 10

| feature | verdad | ganador |
|---|---|---|
| cv | -0.371 | 2.01 |
| enc_cos | 0.261 | 0.291 |
| enc_tani | 0.0827 | 0.0932 |
| enc_cos_rel | -0.23 | -0.2 |
| fs_score | 0 | 0 |
| fs_int | 0 | 0 |
| fs_peaks | 0 | 0 |
| fs_excess | 0 | 0 |
| fs_decoy | 0 | 0 |
| pop | 1.95 | 4.89 |
| log_nsid | 1.95 | 2.94 |
| log_npmid | 0 | 1.95 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0 | 0 |
| analog_score | 0 | 0 |
| is_generated | 0 | 0 |
| mass_err_ppm | 2.19 | -0.098 |
| n_same_formula | 23 | 45 |
| rule_rank | 37 | 1 |

## v31:3:h5_0133 — verdad en el lugar 5 (bin pop 1.0, tani 2.0)

- verdad `CCCCCCCCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCC)OC(=O)CCCCCCCCCCCCCCC` (C47H90O6)
- ganador `CCCCCCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCCCC)OC(=O)CCCCCCCCCCCCC` (C47H90O6); misma fórmula: sí; Tanimoto verdad–ganador 1.00
- isómeros por encima: 4, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 2.49 | 3.24 |
| enc_cos | 0.591 | 0.591 |
| enc_tani | 0.189 | 0.189 |
| enc_cos_rel | -0.0301 | -0.0301 |
| fs_score | 0.12 | 0.089 |
| fs_int | 0.306 | 0.243 |
| fs_peaks | 0.267 | 0.2 |
| fs_excess | 0.102 | 0.0717 |
| fs_decoy | 0.198 | 0.158 |
| pop | 1.39 | 4.2 |
| log_nsid | 1.39 | 4.2 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 1 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.844 | 0.844 |
| analog_score | 0.804 | 0.804 |
| is_generated | 0 | 0 |
| mass_err_ppm | -0.0445 | -0.0445 |
| n_same_formula | 514 | 514 |
| rule_rank | 40 | 0 |

## v31:3:h5_0079 — verdad en el lugar 4 (bin pop 4.0, tani 0.0)

- verdad `CCOC(=O)C1Nc2c(Cl)ccc(C(=O)O)c2C2C=CCC12` (C16H16ClNO4)
- ganador `CCOC(=O)C1=C(N=C2C=CC(=CC2=C1CCC(=O)O)Cl)C` (C16H16ClNO4); misma fórmula: sí; Tanimoto verdad–ganador 0.21
- isómeros por encima: 3, otras fórmulas por encima: 0

| feature | verdad | ganador |
|---|---|---|
| cv | 1.71 | 2.39 |
| enc_cos | 0.561 | 0.649 |
| enc_tani | 0.216 | 0.26 |
| enc_cos_rel | -0.129 | -0.0409 |
| fs_score | 0.232 | 0.24 |
| fs_int | 0.91 | 0.878 |
| fs_peaks | 0.754 | 0.778 |
| fs_excess | 0.8 | 0.638 |
| fs_decoy | 0.027 | 0.171 |
| pop | 2.94 | 1.1 |
| log_nsid | 2.94 | 1.1 |
| log_npmid | 0 | 0 |
| in_coconut | 1 | 0 |
| lib_cos | 0 | 0 |
| nb_tani_max | 0.203 | 0.343 |
| analog_score | 0.139 | 0.161 |
| is_generated | 0 | 0 |
| mass_err_ppm | 0.89 | 0.89 |
| n_same_formula | 1.05e+03 | 1.05e+03 |
| rule_rank | 96 | 70 |
