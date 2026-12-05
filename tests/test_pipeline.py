import json

import numpy as np
import pandas as pd

from src.config import (CAT_FEATURES, DATA_CSV, FORBIDDEN_COLUMNS, INPUT_COLUMNS, NUM_FEATURES,
                        TARGET, TEST_START, TRAIN_END, VAL_END, VAL_START)
from src.data import load_data, temporal_split, xy
from src.pipeline import CONFIGS, build_pipeline


def test_csv_sin_columnas_prohibidas():
    cols = set(pd.read_csv(DATA_CSV, nrows=1).columns)
    assert not cols & set(FORBIDDEN_COLUMNS)


def test_features_sin_columnas_prohibidas_ni_objetivo():
    assert not set(INPUT_COLUMNS) & set(FORBIDDEN_COLUMNS)
    assert TARGET not in INPUT_COLUMNS and "tramo" not in INPUT_COLUMNS


def test_particion_temporal_sin_solape():
    p = temporal_split(load_data())
    assert p["train"].fecha_evento.max() <= TRAIN_END
    assert VAL_START <= p["val"].fecha_evento.min() and p["val"].fecha_evento.max() <= VAL_END
    assert p["test"].fecha_evento.min() >= TEST_START
    assert sum(len(v) for v in p.values()) == len(load_data())


def test_pipeline_se_ajusta_solo_con_train():
    p = temporal_split(load_data())
    X, y = xy(p["train"])
    pipe = build_pipeline("logreg", C=1.0).fit(X, y)
    imp = pipe.named_steps["prep"].named_transformers_["dist"].named_steps["imp"]
    assert np.isclose(imp.statistics_[0], X["distancia_afectacion_m"].median())
    ohe = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    seen = set(ohe.categories_[1])
    assert seen == set(X["provincia"].dropna().unique())  # nada de val/test en las categorias
    # y no vio nada del objetivo de val/test: se puede predecir sobre test sin refit
    Xt, _ = xy(p["test"])
    assert pipe.predict_proba(Xt).shape == (len(Xt), 2)


def test_todas_las_configs_ajustan():
    X, y = xy(temporal_split(load_data())["train"])
    for _, fam, params in CONFIGS:
        build_pipeline(fam, **params).fit(X.head(120), y[:120])


def test_esquema_y_tipos():
    X, _ = xy(temporal_split(load_data())["train"])
    assert list(X.columns) == INPUT_COLUMNS
    for c in NUM_FEATURES:
        assert X[c].dtype == "float64"
    for c in CAT_FEATURES:
        assert X[c].dtype == object
