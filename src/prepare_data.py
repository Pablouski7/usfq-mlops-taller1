"""Lee el snapshot PRIVADO (JSON de ArcGIS) y escribe el CSV saneado del repo.

Uso:
    python -m src.prepare_data --raw /ruta/privada/mit_eventos_adversos_raw_*.json

El JSON crudo contiene datos personales y NUNCA se versiona. El CSV resultante
solo conserva columnas no personales y no filtradoras (ver README y config.py).
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_CSV, DATE_COL, FORBIDDEN_COLUMNS, TARGET

TZ = "America/Guayaquil"  # la capa guarda epoch UTC; la fecha operativa es local
NORMAL = "CIRCULACIÓN NORMAL"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_frame(raw: dict) -> pd.DataFrame:
    rows = []
    for f in raw["features"]:
        a = f["attributes"]
        g = f.get("geometry") or {}
        rows.append({
            "objectid": a["OBJECTID"],
            DATE_COL: a["fecha_en_que_ocurri_el_evento"],
            "zonal": a["zonal"],
            "provincia": a["provincia"],
            "tipo_de_evento": a["tipo_de_evento"],
            "distancia_afectacion_m": a["distancia_afectaci_n_m"],
            "lon": g.get("x"),
            "lat": g.get("y"),
            "tramo": a["nombre_del_tramo_o_sector"],
            "circulacion": a["circulaci_n"],
        })
    df = pd.DataFrame(rows)
    ts = pd.to_datetime(df[DATE_COL], unit="ms", utc=True).dt.tz_convert(TZ)
    df[DATE_COL] = ts.dt.strftime("%Y-%m-%d")
    # 'other' (texto libre en tipo_de_evento_other, no se conserva) y 'OTRO' se unifican
    df["tipo_de_evento"] = df["tipo_de_evento"].replace({"other": "OTRO"}).fillna("OTRO")
    df["zonal"] = df["zonal"].astype(str)
    df[TARGET] = (df["circulacion"] != NORMAL).astype(int)
    return df.drop(columns=["circulacion"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="JSON crudo privado")
    ap.add_argument("--out", default=str(DATA_CSV))
    args = ap.parse_args()

    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    df = build_frame(raw)
    n0 = len(df)
    # Duplicados exactos (todas las columnas salvo objectid): se eliminan
    cols = [c for c in df.columns if c != "objectid"]
    exact = int(df.duplicated(cols).sum())
    df = df.drop_duplicates(cols).sort_values([DATE_COL, "objectid"]).reset_index(drop=True)
    leak = set(df.columns) & set(FORBIDDEN_COLUMNS)
    assert not leak, leak
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"filas crudas={n0} duplicados_exactos_eliminados={exact} filas_csv={len(df)}")
    print(f"positivos={int(df[TARGET].sum())} ({df[TARGET].mean():.1%})")
    print(f"csv={args.out}\nsha256={sha256_file(args.out)}")


if __name__ == "__main__":
    main()
