# Busqueda ampliada: comparacion (CV temporal sobre train+val; test no usado para seleccionar)

Folds: ventana creciente (TimeSeriesSplit, 4 folds, fronteras alineadas a cambio de fecha). CV-AP = media de average_precision por fold; ± = std muestral (ddof=1) entre folds.

| modelo | run_name | run_id | cv_ap_media | cv_ap_std | cv_roc_auc | cv_brier | cv_tiempo_s |
|---|---|---|---|---|---|---|---|
| mejor hgb [optuna-trial] | trial-145-hgb | b00b44637c00490ca1cee0cac2e2abb7 | 0.5348 | 0.2671 | 0.7691 | 0.1352 | 0.8119 |
| mejor svc [optuna-trial] | trial-036-svc | 1f8fc382d9c34a07aaf7676ef0a4e132 | 0.5208 | 0.1154 | 0.7939 | 0.113 | 0.2955 |
| mejor logreg [optuna-trial] | trial-079-logreg | 371ccd1687f246d68c1ea794b05a34f8 | 0.4237 | 0.1254 | 0.8054 | 0.1271 | 0.353 |
| mejor rf [ablation] | abl-rf-n200-d5-balanced+geo-cluster | 36a453a499ee4da48af93ac9687d2083 | 0.3964 | 0.1111 | 0.7245 | 0.1617 | 2.2889 |
| mejor et [sweep] | et-n300-d8-msl3-balanced | cea04116335d457aa39c12349c0c6593 | 0.3368 | 0.1484 | 0.6895 | 0.1827 | 2.2347 |
| baseline v1 (rf-n200-d5-balanced) | rf-n200-d5-balanced | 006e448f32994a058c3ebe34d7ca4f1e | 0.3029 | 0.1066 | 0.6686 | 0.1651 | 2.6256 |
| mejor knn [sweep] | knn-k15-distance | 3c417ba266a443a6bc0f16acfdf15d71 | 0.2832 | 0.1097 | 0.6519 | 0.1309 | 0.1428 |
| mejor cal_rf [sweep] | cal-rf-sigmoid-n200-d5 | 1e9b86e10bd343e3a5573aa56d1930e9 | 0.2043 | 0.0237 | 0.5739 | 0.1408 | 7.6348 |
| Optuna: mejor trial global | trial-145-hgb | b00b44637c00490ca1cee0cac2e2abb7 | 0.5348 | 0.2671 | 0.7691 | 0.1352 | 0.8119 |

## Criterio (fijado antes de buscar, en `src/config.py`)

Mejora significativa si CV-AP(cand) - CV-AP(base) >= 1.0 x max(std base, std cand).

- Baseline: 0.3029 ± 0.1066
- Candidato `trial-145-hgb`: 0.5348 ± 0.2671
- Ganancia 0.2320; umbral 0.2671; folds donde mejora: 3/4
- **SIN MEJORA SIGNIFICATIVA segun criterio CV: `candidate` se conserva en v1**

## Test (observado, no ciego)

Control no ciego (el test del candidato base ya se conocia): se calculo una sola vez tras elegir y no se uso para decidir.

| metrica | valor |
|---|---|
| test_average_precision_observed | 0.2408 |
| test_roc_auc_observed | 0.4037 |
| test_f1_observed | 0.0606 |
| test_recall_observed | 0.0370 |
| test_precision_observed | 0.1667 |
| test_brier_observed | 0.2745 |
| test_prevalence_observed | 0.2784 |
