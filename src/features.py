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


# ---- Iteracion 2: features derivadas (solo informacion disponible al reportar el evento) ----
MACRO_TIPO = {
    "geotecnico": ["DERRUMBE", "DESLAVE", "DESLIZAMIENTO ROTACIONAL", "DESLIZAMIENTO TRASLACIONAL",
                   "CAÍDA DE ROCAS", "CAÍDA DE SUELO", "FALLA DE TALUD", "ASENTAMIENTO", "FLUJO DE TIERRA"],
    "hidrologico": ["ALUVIÓN", "INUNDACIÓN", "FLUJO DE LODO", "FLUJO DE DETRITOS",
                    "ASOLVAMIENTO DE ALCANTARILLA", "SOCAVACIÓN"],
    "social": ["MARCHAS O MANIFESTACIONES"],
    "estructural": ["PÉRDIDA PARCIAL DE LA MESA DE L", "PERDIDA TOTAL DE LA MESA DE LA", "COLAPSO DE PUENTE",
                    "COLAPSO DE ALCANTARILLA", "COLAPSO DE MURO", "DAÑOS EN PUENTE",
                    "ROTURA DE LA CAPA DE RODADURA"],
}
_TIPO2MACRO = {t: m for m, ts in MACRO_TIPO.items() for t in ts}
COSTA = {"MANABÍ", "ESMERALDAS", "EL ORO", "SANTA ELENA", "GUAYAS", "LOS RÍOS", "SANTO DOMINGO DE LOS TSÁCHILAS"}
AMAZONIA = {"MORONA SANTIAGO", "PASTAZA", "ZAMORA CHINCHIPE", "NAPO", "SUCUMBÍOS", "ORELLANA"}


class AddDerived(BaseEstimator, TransformerMixin):
    """Anade macro_tipo, region y macro_x_lluvia (reglas fijas, sin estado aprendido: sin fuga)."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        X["macro_tipo"] = X["tipo_de_evento"].map(_TIPO2MACRO).fillna("otro")
        X["region"] = np.where(X["provincia"].isin(COSTA), "costa",
                               np.where(X["provincia"].isin(AMAZONIA), "amazonia", "sierra"))
        mes = pd.to_datetime(X["fecha_evento"], errors="coerce").dt.month
        lluvia = np.where(mes.isin(RAINY_MONTHS), "lluvia", "seca")
        X["macro_x_lluvia"] = X["macro_tipo"] + "_" + lluvia
        return X


class ClusterLabel(BaseEstimator, TransformerMixin):
    """KMeans sobre (lon, lat) ajustado solo con los datos de fit; devuelve la etiqueta (1 columna)."""

    def __init__(self, n_clusters=6, seed=42):
        self.n_clusters, self.seed = n_clusters, seed

    def fit(self, X, y=None):
        from sklearn.cluster import KMeans
        self.km_ = KMeans(n_clusters=self.n_clusters, n_init=5, random_state=self.seed).fit(X)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return self.km_.predict(X).reshape(-1, 1).astype(str)

    def get_feature_names_out(self, input_features=None):
        return np.array(["cluster"])
