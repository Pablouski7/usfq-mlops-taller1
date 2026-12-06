"""Construccion del Pipeline sklearn (preprocesamiento + modelo)."""
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer, OneHotEncoder, StandardScaler,
                                   TargetEncoder)
from sklearn.svm import SVC

from src.config import CAT_FEATURES, DATE_COL, SEED
from src.features import AddDerived, ClusterLabel, DateFeatures, log1p_nonneg


DEFAULT_FEATS = {"macro": False, "region": False, "inter": False, "dist_bins": False,
                 "geo": "raw", "cat_enc": "ohe", "n_clusters": 6}


def build_preprocessor(feats=None, layout="iter2") -> ColumnTransformer:
    """Todo se ajusta solo con los datos de fit (dentro del pipeline/fold).

    `feats` (iteracion 2): macro / region / inter (macro x lluvia) / dist_bins (cuartiles),
    geo in {raw, cluster, both}, cat_enc in {ohe, te} (TargetEncoder con cross-fitting interno).

    `layout` fija el ORDEN de los bloques de columnas. Los transformadores son los mismos, pero el orden
    cambia el resultado de los modelos con submuestreo de features (RandomForest/ExtraTrees):
      - "iter1": cat, dist, coords, fecha  (el usado por los 7 runs y el modelo v1; `src.train`)
      - "iter2": cat, dist, fecha, coords, ...  (el usado por todos los runs de la iteracion 2)
    """
    assert layout in ("iter1", "iter2"), layout
    f = {**DEFAULT_FEATS, **(feats or {})}
    ohe = lambda: OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False)
    imp_c = lambda: SimpleImputer(strategy="constant", fill_value="OTRO")
    dist = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(log1p_nonneg, validate=False)),
        ("sc", StandardScaler()),
    ])
    coords = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    fecha = Pipeline([("fe", DateFeatures()), ("imp", SimpleImputer(strategy="most_frequent"))])
    if f["cat_enc"] == "te":
        te = lambda: Pipeline([("imp", imp_c()), ("te", TargetEncoder(target_type="binary", random_state=SEED)),
                               ("sc", StandardScaler())])
        cats = [("cat_ohe", Pipeline([("imp", imp_c()), ("ohe", ohe())]), ["zonal"]),
                ("cat_te", te(), ["provincia", "tipo_de_evento"])]
    else:
        cats = [("cat", Pipeline([("imp", imp_c()), ("ohe", ohe())]), CAT_FEATURES)]
    if layout == "iter1":
        assert feats is None, "la iteracion 1 no usa features derivadas"
        return ColumnTransformer(cats + [("dist", dist, ["distancia_afectacion_m"]), ("coords", coords, ["lon", "lat"]),
                                         ("fecha", fecha, [DATE_COL])], remainder="drop")
    parts = cats + [("dist", dist, ["distancia_afectacion_m"]), ("fecha", fecha, [DATE_COL])]
    if f["geo"] in ("raw", "both"):
        parts.append(("coords", coords, ["lon", "lat"]))
    if f["geo"] in ("cluster", "both"):
        parts.append(("cluster", Pipeline([
            ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
            ("lab", ClusterLabel(f["n_clusters"], SEED)), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), ["lon", "lat"]))
    if f["dist_bins"]:
        parts.append(("dbin", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("kb", KBinsDiscretizer(n_bins=4, encode="onehot-dense", strategy="quantile",
                                         quantile_method="averaged_inverted_cdf")),
        ]), ["distancia_afectacion_m"]))
    derived = [c for c, k in (("macro_tipo", "macro"), ("region", "region"), ("macro_x_lluvia", "inter")) if f[k]]
    if derived:
        parts.append(("derived", ohe(), derived))
    ct = ColumnTransformer(parts, remainder="drop")
    return Pipeline([("derive", AddDerived()), ("ct", ct)]) if derived else ct


def make_estimator(family: str, **params):
    if family == "logreg":
        if params.get("penalty") in ("l1", "elasticnet"):
            params = {"solver": "saga", **params}
        return LogisticRegression(max_iter=3000, random_state=SEED, **params)
    if family == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=2, **params)
    if family == "et":
        return ExtraTreesClassifier(random_state=SEED, n_jobs=2, **params)
    if family == "hgb":
        return HistGradientBoostingClassifier(random_state=SEED, **params)
    if family == "svc":
        return SVC(probability=True, random_state=SEED, **params)
    if family == "knn":
        return KNeighborsClassifier(**params)
    if family == "cal_rf":  # RandomForest calibrado (sigmoid/isotonic, cv=3)
        method = params.pop("method", "sigmoid")
        return CalibratedClassifierCV(RandomForestClassifier(random_state=SEED, n_jobs=2, **params),
                                      method=method, cv=3)
    raise ValueError(family)


def build_pipeline(family: str, feats=None, layout="iter2", **params) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(feats, layout)), ("clf", make_estimator(family, **dict(params)))])


# Rango de complejidad usado en la seleccion (menor = mas simple)
COMPLEXITY = {"logreg": 1, "knn": 1, "svc": 2, "hgb": 2, "rf": 3, "et": 3, "cal_rf": 4}

CONFIGS = [
    ("logreg-C0.1-balanced", "logreg", {"C": 0.1, "class_weight": "balanced"}),
    ("logreg-C1-balanced", "logreg", {"C": 1.0, "class_weight": "balanced"}),
    ("logreg-C1-sinpeso", "logreg", {"C": 1.0, "class_weight": None}),
    ("rf-n200-d5-balanced", "rf", {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 3,
                                   "class_weight": "balanced_subsample"}),
    ("rf-n300-d10-balanced", "rf", {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2,
                                    "class_weight": "balanced_subsample"}),
    ("rf-n100-dNone-sinpeso", "rf", {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1,
                                     "class_weight": None}),
    ("hgb-lr0.05-d3-balanced", "hgb", {"learning_rate": 0.05, "max_depth": 3, "max_iter": 150,
                                       "class_weight": "balanced"}),
]
