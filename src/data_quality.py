"""Perfil de calidad del CSV saneado: esquema, faltantes, duplicados, objetivo por particion, solape de tramos."""
import json

from src.config import DATA_CSV, REPORTS, TARGET
from src.data import load_data, temporal_split
from src.prepare_data import sha256_file


def main():
    df = load_data()
    parts = temporal_split(df)
    cols_dup = [c for c in df.columns if c != "objectid"]
    clave = ["fecha_evento", "provincia", "tipo_de_evento", "tramo"]
    tr = set(parts["train"].tramo.dropna())
    rep = {
        "sha256": sha256_file(DATA_CSV), "filas": len(df), "columnas": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "faltantes": {c: int(n) for c, n in df.isna().sum().items() if n},
        "duplicados_exactos_en_csv": int(df.duplicated(cols_dup).sum()),
        "duplicados_misma_fecha_provincia_tipo_tramo": int(df.duplicated(clave, keep=False).sum()),
        "criterio_duplicados": "sin ID de siniestro; exacto = todas las columnas salvo objectid (eliminados en prepare_data); "
                               "probable = misma fecha, provincia, tipo y tramo (solo se reporta, no se elimina)",
        "objetivo_global": {"positivos": int(df[TARGET].sum()), "prevalencia": round(float(df[TARGET].mean()), 4)},
        "particiones": {k: {"filas": len(v), "positivos": int(v[TARGET].sum()), "prevalencia": round(float(v[TARGET].mean()), 4),
                            "fecha_min": v.fecha_evento.min(), "fecha_max": v.fecha_evento.max()} for k, v in parts.items()},
        "tramos_de_val_o_test_que_tambien_estan_en_train": {
            k: int(parts[k].tramo.isin(tr).sum()) for k in ("val", "test")},
        "fechas_atipicas_antes_2020": int((df.fecha_evento < "2020-01-01").sum()),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "data_quality.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
