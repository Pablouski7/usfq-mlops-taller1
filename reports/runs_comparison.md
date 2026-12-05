# Comparacion de runs (validacion)

Metrica principal: `average_precision` (val). Experimento `taller1-mit-eventos-adversos`.

| run_id | runName | model_family | complexity_rank | val_average_precision | val_roc_auc | val_f1 | val_recall | val_precision | val_brier | fit_time_s | predict_time_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1ac39fcfc8d94025adcc49340c64987a | rf-n200-d5-balanced | rf | 3 | 0.3967 | 0.6905 | 0.3467 | 0.65 | 0.2364 | 0.2208 | 0.7212 | 0.0542 |
| f538e02ca71b4225926f5b06da7c10e1 | rf-n100-dNone-sinpeso | rf | 3 | 0.3724 | 0.6688 | 0.25 | 0.15 | 0.75 | 0.1467 | 0.2189 | 0.0546 |
| 9400e78a349a42cfa3cc3092b5faa5ad | logreg-C1-balanced | logreg | 1 | 0.3506 | 0.6876 | 0.3333 | 0.65 | 0.2241 | 0.2879 | 0.0279 | 0.0102 |
| 607bb0d33d27451fbc0617723a388754 | rf-n300-d10-balanced | rf | 3 | 0.3432 | 0.6595 | 0.3111 | 0.35 | 0.28 | 0.181 | 0.786 | 0.0666 |
| 1bf3a923eeac4ecf863e57b969dddc51 | logreg-C1-sinpeso | logreg | 1 | 0.3385 | 0.6686 | 0.3077 | 0.3 | 0.3158 | 0.1982 | 0.04 | 0.0102 |
| 7e216c7c2ba842458a87c16768f6e7e9 | logreg-C0.1-balanced | logreg | 1 | 0.3185 | 0.6799 | 0.3736 | 0.85 | 0.2394 | 0.2906 | 0.0329 | 0.0134 |
| cc66c4a24c034494a49c002f5b7403ac | hgb-lr0.05-d3-balanced | hgb | 2 | 0.2619 | 0.6356 | 0.3514 | 0.65 | 0.2407 | 0.2689 | 0.1158 | 0.0123 |

## Criterio de seleccion

1. Maximo `val_average_precision` = 0.3967.
2. Se consideran empatados los runs a menos de 0.01 de ese maximo (1: rf-n200-d5-balanced).
3. Dentro de la banda se elige el de menor complejidad (logreg < hgb < rf) y, a igualdad, el de menor `fit_time_s`.

**Candidato: `rf-n200-d5-balanced`** (run_id `1ac39fcfc8d94025adcc49340c64987a`).
