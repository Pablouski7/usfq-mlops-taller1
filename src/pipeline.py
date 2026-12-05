"""Construccion del Pipeline sklearn (preprocesamiento + modelo)."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CAT_FEATURES, DATE_COL, SEED
from src.features import DateFeatures, log1p_nonneg


def build_preprocessor() -> ColumnTransformer:
    """Todo se ajusta solo con train (fit del Pipeline completo sobre X_train)."""
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="OTRO")),
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                              sparse_output=False)),
    ])
    dist = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(log1p_nonneg, validate=False)),
        ("sc", StandardScaler()),
    ])
    coords = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
    ])
    fecha = Pipeline([
        ("fe", DateFeatures()),
        ("imp", SimpleImputer(strategy="most_frequent")),
    ])
    return ColumnTransformer([
        ("cat", cat, CAT_FEATURES),
        ("dist", dist, ["distancia_afectacion_m"]),
        ("coords", coords, ["lon", "lat"]),
        ("fecha", fecha, [DATE_COL]),
    ], remainder="drop")


def make_estimator(family: str, **params):
    if family == "logreg":
        return LogisticRegression(max_iter=2000, random_state=SEED, **params)
    if family == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=2, **params)
    if family == "hgb":
        return HistGradientBoostingClassifier(random_state=SEED, **params)
    raise ValueError(family)


def build_pipeline(family: str, **params) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("clf", make_estimator(family, **params))])


# Rango de complejidad usado en la seleccion (menor = mas simple)
COMPLEXITY = {"logreg": 1, "hgb": 2, "rf": 3}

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
