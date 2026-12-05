"""Lluvia diaria ERA5 (Open-Meteo Historical/Archive API) en el centroide de cada canton -> agregado semanal.

Uso: python -m src.prepare_rain --cache "<.../snapshot_privado>/open_meteo_era5_20261205"
El cache (JSON por lote) queda fuera del repo; se versiona solo el agregado semanal con su hash.
Limites de la API gratuita (uso no comercial): <10.000 llamadas/dia, 600/min; se hacen lotes
de 5 cantones con pausa y reintento con espera ante HTTP 429.
Datos: ERA5 (Copernicus C3S) via Open-Meteo, CC BY 4.0 (https://open-meteo.com/en/license).
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.prepare_data import sha256_file
from src.prepare_sgr import CANTONES_CSV, DATA

START, END = "2024-12-02", "2026-08-30"      # lunes de la semana previa a 2025-W01 .. domingo de 2026-W35
URL = "https://archive-api.open-meteo.com/v1/archive"
RAIN_CSV = DATA / "lluvia_semanal_canton_20261205.csv"
BATCH = 5


def fetch_batch(lats, lons):
    q = urllib.parse.urlencode({"latitude": ",".join(map(str, lats)), "longitude": ",".join(map(str, lons)),
                                "start_date": START, "end_date": END, "daily": "precipitation_sum",
                                "timezone": "America/Guayaquil"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{URL}?{q}", timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            wait = 70 * (attempt + 1)
            print(f"HTTP {e.code}; espero {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("API no disponible")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    cache = Path(ap.parse_args().cache)
    cache.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(CANTONES_CSV)
    daily = []
    for b in range(0, len(tab), BATCH):
        sub = tab.iloc[b:b + BATCH]
        f = cache / f"lote_{b:04d}.json"
        if not f.exists():
            res = fetch_batch(sub["lat_c"].tolist(), sub["lon_c"].tolist())
            f.write_text(json.dumps(res), encoding="utf-8")
            time.sleep(8)
        res = json.loads(f.read_text(encoding="utf-8"))
        res = res if isinstance(res, list) else [res]
        for cid, r in zip(sub["canton_id"], res):
            d = pd.DataFrame({"fecha": r["daily"]["time"], "mm": r["daily"]["precipitation_sum"]})
            d["canton_id"] = cid
            daily.append(d)
        print(f"lote {b // BATCH + 1}/{-(-len(tab) // BATCH)}", flush=True)
    d = pd.concat(daily)
    d["fecha"] = pd.to_datetime(d["fecha"])
    d["semana"] = (d["fecha"] - pd.to_timedelta(d["fecha"].dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    w = d.groupby(["canton_id", "semana"]).agg(lluvia_suma=("mm", "sum"), lluvia_max_dia=("mm", "max"),
                                               n_dias=("mm", "count")).reset_index()
    w = w[w["n_dias"] == 7].drop(columns="n_dias").round(2)       # solo semanas completas
    w.to_csv(RAIN_CSV, index=False)
    print(f"{len(w)} filas semanales; sha256={sha256_file(RAIN_CSV)}; faltantes={int(w['lluvia_suma'].isna().sum())}")


if __name__ == "__main__":
    main()
