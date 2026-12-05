"""Snapshot SGR (JSON ArcGIS, privado) + geometria de cantones -> CSV saneados versionables.

Uso (local, con el snapshot privado):
    python -m src.prepare_sgr --snapshot "<.../snapshot_privado>"

Genera en data/raw/:
  sgr_eventos_viales_20261205.csv    11.810 eventos SGR (solo campos no personales) + canton_id
  cantones_ecu_20261205.csv          tabla de cantones (id, nombre, provincia derivada, region, centroide)
  mit_canton_20261205.csv            MIT 2025-2026 con canton_id (punto en poligono)
  cantones_geoboundaries_adm2_simplificado.geojson   geometria simplificada (CC BY 3.0 IGO)
  y reports/sgr_matching.json (informe de emparejamiento de nombres de canton).
"""
import argparse
import collections
import glob
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import COSTA_PROV, AMAZONIA_PROV, ROOT, REPORTS
from src.geo import ALIASES, Cantones, norm_name
from src.prepare_data import sha256_file

DATA = ROOT / "data" / "raw"
STAMP = "20261205"
SGR_CSV = DATA / f"sgr_eventos_viales_{STAMP}.csv"
CANTONES_CSV = DATA / f"cantones_ecu_{STAMP}.csv"
MIT_CANTON_CSV = DATA / f"mit_canton_{STAMP}.csv"
GEO_SIMPL = DATA / "cantones_geoboundaries_adm2_simplificado.geojson"
KEEP = ["objectid", "provincia", "canton", "latitud", "longitud", "evento", "causa", "categoriadelevento",
        "fechadelevento", "niveldelevento", "categoriadelavia", "estadoactualdelaviaodelinf",
        "metroslinealesdeviasafectadas", "puentesafectados", "fechadecierredelevento", "viaalterna"]


def region_of(prov):
    if prov == "GALÁPAGOS":
        return "insular"
    return "costa" if prov in COSTA_PROV else "amazonia" if prov in AMAZONIA_PROV else "sierra"


def load_sgr(snapshot):
    rows = []
    for f in sorted(glob.glob(str(Path(snapshot) / "sgr_event_adv_host_20261205" / "p*.json"))):
        rows += [x["attributes"] for x in json.loads(Path(f).read_text(encoding="utf-8"))["features"]]
    df = pd.DataFrame(rows)
    assert set(df.columns) == set(KEEP), set(df.columns) ^ set(KEEP)   # ningun campo personal/inesperado
    # fecha: la capa guarda la fecha a medianoche UTC => la fecha del evento es la fecha UTC
    df["fecha"] = pd.to_datetime(df["fechadelevento"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    df = df.drop(columns=["fechadelevento"]).sort_values(["fecha", "objectid"]).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    snap = Path(ap.parse_args().snapshot)
    geo_dir = snap / "geo_geoboundaries_ecu_adm2"
    cant = Cantones(geo_dir / "geoBoundaries-ECU-ADM2.geojson")
    sgr = load_sgr(snap)

    # --- emparejamiento de nombres SGR -> geometria (+ punto en poligono como control/relleno)
    gname = [norm_name(n) for n in cant.names]
    by_name = collections.defaultdict(list)
    for i, n in enumerate(gname):
        by_name[n].append(i)
    pip = cant.locate(sgr["longitud"].to_numpy(float), sgr["latitud"].to_numpy(float))
    final, method = [], []
    for k, (nm, p) in enumerate(zip(sgr["canton"], pip)):
        key = ALIASES.get(norm_name(nm), norm_name(nm))
        cands = by_name.get(key, [])
        if len(cands) == 1:
            final.append(cands[0]); method.append("nombre")
        elif len(cands) > 1:                       # homonimos (BOLIVAR, OLMEDO): decide el punto
            final.append(p if p in cands else -1); method.append("nombre+punto" if p in cands else "sin_match")
        elif p >= 0:
            final.append(p); method.append("punto")
        else:
            final.append(-1); method.append("sin_match")
    sgr["canton_idx"], sgr["match"] = final, method
    unmatched = sgr[sgr["canton_idx"] < 0]
    disagree = sgr[(sgr["match"] == "nombre") & (pip >= 0) & (pip != sgr["canton_idx"])]
    sgr["canton_id"] = [cant.ids[i] if i >= 0 else "" for i in sgr["canton_idx"]]

    # --- provincia derivada por canton (voto mayoritario de eventos SGR emparejados)
    prov_vote = sgr[sgr["canton_idx"] >= 0].groupby("canton_idx")["provincia"].agg(lambda s: s.value_counts().index[0]).to_dict()

    # --- MIT -> canton por punto en poligono (2025-01-01..2026-08-31)
    mit = pd.read_csv(DATA / "mit_eventos_adversos_20261205.csv")
    mit_all = len(mit)
    mit = mit[(mit["fecha_evento"] >= "2025-01-01") & (mit["fecha_evento"] <= "2026-08-31")].copy()
    n_sin_coord = int(mit[["lon", "lat"]].isna().any(axis=1).sum())
    mit["canton_idx"] = cant.locate(mit["lon"].to_numpy(float), mit["lat"].to_numpy(float))
    mit_fuera = int(((mit["canton_idx"] < 0) & mit[["lon", "lat"]].notna().all(axis=1)).sum())
    for i, p in mit[mit["canton_idx"] >= 0].groupby("canton_idx")["provincia"].agg(lambda s: s.value_counts().index[0]).items():
        prov_vote.setdefault(i, p)
    mit["canton_id"] = [cant.ids[i] if i >= 0 else "" for i in mit["canton_idx"]]

    # --- tabla de cantones
    ids_dup = [n for n, v in by_name.items() if len(v) > 1]
    rows = []
    for i in range(len(cant)):
        lon, lat = cant.centroid(i)
        prov = prov_vote.get(i, "")
        label = cant.names[i] + (f" ({prov})" if norm_name(cant.names[i]) in ids_dup and prov else "")
        rows.append({"canton_id": cant.ids[i], "canton": label, "provincia": prov,
                     "region": region_of(prov) if prov else "", "lon_c": round(lon, 5), "lat_c": round(lat, 5)})
    tab = pd.DataFrame(rows)

    DATA.mkdir(parents=True, exist_ok=True)
    out = sgr.drop(columns=["canton_idx", "match"])
    out.to_csv(SGR_CSV, index=False, encoding="utf-8")
    tab.to_csv(CANTONES_CSV, index=False, encoding="utf-8")
    mit.drop(columns=["canton_idx"])[["objectid", "fecha_evento", "restringida", "canton_id"]].to_csv(
        MIT_CANTON_CSV, index=False, encoding="utf-8")
    shutil.copy(geo_dir / "geoBoundaries-ECU-ADM2_simplified.geojson", GEO_SIMPL)

    rep = {
        "sgr_filas": len(sgr), "sgr_match_metodo": dict(collections.Counter(sgr["match"])),
        "sgr_sin_match": int(len(unmatched)),
        "sgr_nombres_sin_match": sorted(unmatched["canton"].unique().tolist()),
        "sgr_nombre_vs_punto_discrepantes": int(len(disagree)),
        "sgr_nombres_alias_usados": sorted({c for c in sgr["canton"].unique() if ALIASES.get(norm_name(c))
                                            and ALIASES[norm_name(c)] != norm_name(c)}),
        "sgr_nombres_emparejados_por_punto": sorted(sgr[sgr["match"] == "punto"]["canton"].unique().tolist()),
        "cantones_geometria": len(cant), "cantones_con_evento_sgr": int(sgr[sgr["canton_idx"] >= 0]["canton_idx"].nunique()),
        "mit_filas_total": mit_all, "mit_en_ventana_2025_01_a_2026_08": int(len(mit)),
        "mit_sin_coordenadas_excluidos": n_sin_coord, "mit_con_coord_fuera_de_poligonos": mit_fuera,
        "mit_asignados": int((mit["canton_id"] != "").sum()),
        "sha256": {p.name: sha256_file(p) for p in (SGR_CSV, CANTONES_CSV, MIT_CANTON_CSV, GEO_SIMPL)},
        "sha256_geometria_completa_privada": sha256_file(geo_dir / "geoBoundaries-ECU-ADM2.geojson"),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "sgr_matching.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
