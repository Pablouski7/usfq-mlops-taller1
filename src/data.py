"""Carga del CSV saneado y particion temporal train / val / test."""
import pandas as pd

from src.config import (DATA_CSV, DATE_COL, INPUT_COLUMNS, TARGET, TEST_START,
                        TRAIN_END, VAL_END, VAL_START)


def load_data(path=DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"zonal": str})
    df["zonal"] = df["zonal"].astype(str)
    for c in ("distancia_afectacion_m", "lon", "lat"):
        df[c] = df[c].astype(float)
    return df


def temporal_split(df: pd.DataFrame) -> dict:
    d = df[DATE_COL]
    return {
        "train": df[d <= TRAIN_END].reset_index(drop=True),
        "val": df[(d >= VAL_START) & (d <= VAL_END)].reset_index(drop=True),
        "test": df[d >= TEST_START].reset_index(drop=True),
    }


def xy(part: pd.DataFrame):
    return part[INPUT_COLUMNS].copy(), part[TARGET].astype(int).to_numpy()


def load_trainval() -> pd.DataFrame:
    """Train+val (fecha <= VAL_END) ordenado por fecha. El test jamas se incluye (CV de la etapa 2)."""
    df = load_data()
    df = df[df[DATE_COL] <= VAL_END].sort_values(DATE_COL, kind="mergesort").reset_index(drop=True)
    return df
