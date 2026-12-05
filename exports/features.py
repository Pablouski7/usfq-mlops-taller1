"""Transformadores propios, importables (necesarios para cargar el modelo desde MLflow)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAINY_MONTHS = (1, 2, 3, 4, 5)  # temporada lluviosa (invierno costa/sierra), enero-mayo


class DateFeatures(BaseEstimator, TransformerMixin):
    """Deriva features de la fecha del evento (sin estado aprendido: no hay fuga).

    Entrada: DataFrame con una columna de fechas (texto ISO). Salida: 5 columnas
    numericas: mes (sin/cos), dia de la semana (sin/cos) y temporada lluviosa.
    No se usa el anio: extrapolaria fuera del rango de entrenamiento.
    """

    def fit(self, X, y=None):
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        s = pd.to_datetime(pd.Series(np.asarray(X).ravel()), errors="coerce")
        mes = s.dt.month.astype(float)
        dow = s.dt.dayofweek.astype(float)
        out = np.column_stack([
            np.sin(2 * np.pi * mes / 12), np.cos(2 * np.pi * mes / 12),
            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
            mes.isin(RAINY_MONTHS).astype(float).where(mes.notna()),
        ])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["mes_sin", "mes_cos", "dow_sin", "dow_cos", "temporada_lluviosa"])


def log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))
