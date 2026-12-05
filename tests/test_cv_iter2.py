import numpy as np

from src.config import CV_N_SPLITS, TEST_START, VAL_END
from src.cv import temporal_cv_splits
from src.data import load_data, load_trainval, xy
from src.pipeline import build_pipeline


def test_trainval_nunca_incluye_test():
    df = load_trainval()
    assert df["fecha_evento"].max() <= VAL_END
    assert (df["fecha_evento"] < TEST_START).all()
    assert len(df) + (load_data()["fecha_evento"] >= TEST_START).sum() == len(load_data())


def test_folds_ordenados_sin_solape_y_con_positivos():
    df = load_trainval()
    _, y = xy(df)
    d = df["fecha_evento"].to_numpy()
    sp = temporal_cv_splits(d)
    assert len(sp) == CV_N_SPLITS
    prev_end = 0
    for tr, va in sp:
        assert set(tr).isdisjoint(va)
        assert tr[0] == 0 and tr[-1] + 1 == va[0]            # ventana creciente, contigua
        assert d[tr].max() < d[va].min()                    # train estrictamente anterior (sin empates)
        assert va[0] >= prev_end                             # folds de validacion disjuntos y ordenados
        prev_end = va[-1] + 1
        assert y[va].sum() > 0 and (1 - y[va]).sum() > 0     # ambas clases en cada fold
    assert all(d[va].max() <= VAL_END for _, va in sp)


def test_features_iter2_ajustan_sin_fuga_de_test():
    df = load_trainval()
    X, y = xy(df)
    for feats in ({"macro": True, "region": True, "inter": True}, {"geo": "both", "dist_bins": True},
                  {"cat_enc": "te"}):
        p = build_pipeline("logreg", feats, C=1.0).fit(X.iloc[:200], y[:200])
        assert p.predict_proba(X.iloc[200:]).shape == (len(X) - 200, 2)
