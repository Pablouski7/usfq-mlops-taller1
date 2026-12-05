"""Genera notebooks/01_EDA.ipynb (sin salidas). Se ejecuta aparte con nbconvert.

Uso:  python -m src.eda            # escribe el notebook
      python -m src.eda --script   # imprime el codigo concatenado (depuracion)

Solo usa el CSV saneado y src.data (carga + particion temporal). No depende de nbformat.
Las secciones 2 y 3 describen el test (descriptivo); la seccion 7 usa SOLO train para asociaciones
y val solo para comprobar estabilidad. Ninguna decision de modelado se toma con test.
"""
import json
import sys
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "01_EDA.ipynb"

CELLS = []


def md(t):
    CELLS.append(("markdown", t.strip("\n")))


def code(t):
    CELLS.append(("code", t.strip("\n")))


# --------------------------------------------------------------------------------------------
md("""
# EDA: Eventos Adversos de la Red Vial Estatal (MIT, Taller 1 MLOps)

Usa **solo** el CSV saneado `data/raw/mit_eventos_adversos_20261205.csv` y las funciones de partición del repo
(`src.data.load_data`, `src.data.temporal_split`). Las figuras se guardan además en `reports/figures/eda_*.png`.

**Regla:** las secciones 2 y 3 describen también el test (para explicar el mal desempeño ya observado); las
asociaciones feature-objetivo de la sección 7 se calculan **solo con train** y val solo se usa para ver si se mantienen.
Ninguna decisión de modelado sale de mirar test.
""")

code("""
import hashlib, os, sys
from pathlib import Path
ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

from src.config import DATA_CSV, TARGET, DATE_COL, TRAIN_END, VAL_START, VAL_END, TEST_START, CAT_FEATURES, NUM_FEATURES
from src.data import load_data, temporal_split

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
COL = {0: "#4c78a8", 1: "#e45756"}
PCOL = {"train": "#4c78a8", "val": "#f58518", "test": "#54a24b"}
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False})

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"eda_{name}.png", dpi=130)
    plt.show()

def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z**2 / np.maximum(n, 1)
    c = (p + z**2 / (2 * np.maximum(n, 1))) / den
    h = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z**2 / (4 * np.maximum(n, 1)**2)) / den
    return c - h, c + h

df = load_data()
df["fecha"] = pd.to_datetime(df[DATE_COL])
parts = temporal_split(df)
df["particion"] = np.select([df[DATE_COL] <= TRAIN_END, df[DATE_COL] >= TEST_START], ["train", "test"], "val")
print(len(df), "filas;", {k: len(v) for k, v in parts.items()})
""")

# 1 -------------------------------------------------------------------------------------------
md("## 1. Resumen del dataset")
code("""
sha = hashlib.sha256(Path(DATA_CSV).read_bytes()).hexdigest()
print("archivo:", Path(DATA_CSV).name)
print("sha256 :", sha)
print("filas x columnas:", df.drop(columns=["fecha", "particion"]).shape)
base = df.drop(columns=["fecha", "particion"])
resumen = pd.DataFrame({"dtype": base.dtypes.astype(str), "no_nulos": base.notna().sum(), "faltantes": base.isna().sum(),
                        "% faltante": (base.isna().mean() * 100).round(1), "distintos": base.nunique()})
display(resumen)
cols_sin_id = [c for c in base.columns if c != "objectid"]
dup_exacto = int(base.duplicated(subset=cols_sin_id).sum())
dup_prob = base.duplicated(subset=[DATE_COL, "provincia", "tipo_de_evento", "tramo"], keep=False)
print("duplicados exactos (todas las columnas salvo objectid):", dup_exacto)
print("filas en grupos 'probables' (misma fecha, provincia, tipo y tramo; tramo no nulo):",
      int((dup_prob & base["tramo"].notna()).sum()), "| objectid duplicados:", int(base.objectid.duplicated().sum()))
fal = resumen.loc[resumen.faltantes > 0, "% faltante"].sort_values()
fig, ax = plt.subplots(figsize=(6, 2.6))
fal.plot.barh(ax=ax, color="#e45756")
for i, v in enumerate(fal): ax.text(v + .2, i, f"{v}%", va="center")
ax.set_xlabel("% de filas con dato faltante"); ax.set_title("Faltantes por columna")
savefig("faltantes")
cond = pd.DataFrame({"lon/lat faltante": df.lon.isna(), "dist faltante": df.distancia_afectacion_m.isna()})
print("tasa restringida | dist faltante:", df.groupby(df.distancia_afectacion_m.isna())[TARGET].agg(["size", "mean"]).round(3).to_dict("index"))
print("tasa restringida | lon/lat faltante:", df.groupby(df.lon.isna())[TARGET].agg(["size", "mean"]).round(3).to_dict("index"))
""")
md("@@S1@@")

# 2 -------------------------------------------------------------------------------------------
md("## 2. Variable objetivo (`restringida`)")
code("""
glob = df[TARGET].agg(["size", "sum", "mean"])
print(f"global: n={int(glob['size'])}, positivos={int(glob['sum'])}, prevalencia={glob['mean']:.3f}")
tab = df.groupby("particion")[TARGET].agg(filas="size", positivos="sum", prevalencia="mean").loc[["train", "val", "test"]]
tab["IC95% prev. (Wilson)"] = [f"{a:.2f}-{b:.2f}" for a, b in zip(*wilson(tab.positivos, tab.filas))]
tab["fecha_min"] = [parts[k][DATE_COL].min() for k in tab.index]; tab["fecha_max"] = [parts[k][DATE_COL].max() for k in tab.index]
display(tab.round(3))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
vc = df[TARGET].value_counts().sort_index()
ax[0].bar(["normal (0)", "restringida (1)"], vc.values, color=[COL[0], COL[1]])
for i, v in enumerate(vc.values): ax[0].text(i, v, f"{v}\\n({v/len(df):.1%})", ha="center", va="bottom")
ax[0].set_title("Global"); ax[0].set_ylim(0, vc.max() * 1.2)
lo, hi = wilson(tab.positivos, tab.filas)
ax[1].bar(tab.index, tab.prevalencia, color=[PCOL[k] for k in tab.index], yerr=[tab.prevalencia - lo, hi - tab.prevalencia], capsize=4)
for i, (p, n, k) in enumerate(zip(tab.prevalencia, tab.filas, tab.positivos)): ax[1].text(i, p + .09, f"{p:.1%}\\n{k}/{n}", ha="center")
ax[1].set_ylim(0, .55); ax[1].set_title("Prevalencia por partición (IC95% Wilson)")
savefig("objetivo")
from scipy.stats import chi2_contingency
ct = pd.crosstab(df.particion, df[TARGET])
print("chi2 prevalencia ~ partición (3 grupos): p =", round(chi2_contingency(ct)[1], 4))
ct2 = pd.crosstab(df.particion.isin(["test"]), df[TARGET]); print("test vs train+val: p =", round(chi2_contingency(ct2)[1], 4))
""")
md("@@S2@@")

# 3 -------------------------------------------------------------------------------------------
md("## 3. Temporal")
code("""
df["mes"] = df.fecha.dt.to_period("M")
print("filas por año:"); display(df.groupby(df.fecha.dt.year)[TARGET].agg(filas="size", positivos="sum", prevalencia="mean").round(2))
pre = df[df.fecha < "2020-01-01"]
print("fechas < 2020:", len(pre), "filas, positivos:", int(pre[TARGET].sum()), "; años:", sorted(int(a) for a in pre.fecha.dt.year.unique()))
print("fechas 2020-2024:", int(((df.fecha >= '2020-01-01') & (df.fecha < '2025-01-01')).sum()), "filas;  desde 2025-01:", int((df.fecha >= '2025-01-01').sum()), "filas")
mm = df[df.fecha >= "2025-01-01"].groupby("mes")[TARGET].agg(n="size", k="sum").reindex(pd.period_range("2025-01", df.mes.max(), freq="M"), fill_value=0)
mm["prev"] = mm.k / mm.n.replace(0, np.nan)
x = np.arange(len(mm)); lab = [str(p) for p in mm.index]
b_val, b_test = lab.index("2026-01") - .5, lab.index("2026-07") - .5
fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
ax[0].bar(x, mm.n - mm.k, color=COL[0], label="normal"); ax[0].bar(x, mm.k, bottom=mm.n - mm.k, color=COL[1], label="restringida")
ax[0].set_ylabel("eventos por mes"); ax[0].legend(loc="upper left")
ax[0].annotate("2025-07: carga masiva", (lab.index("2025-07"), mm.loc["2025-07", "n"]), xytext=(lab.index("2025-07") + 1.2, mm.loc["2025-07", "n"] - 8), arrowprops=dict(arrowstyle="->"))
ax[1].plot(x, mm.prev, "o-", color=COL[1]); lo, hi = wilson(mm.k, mm.n); ok = mm.n > 0
ax[1].vlines(x[ok], lo[ok], hi[ok], color=COL[1], alpha=.3)
for i, n in enumerate(mm.n): ax[1].text(i, -.07, f"n={n}", ha="center", fontsize=7, color="gray")
ax[1].axhline(df[TARGET].mean(), color="k", ls=":", lw=1, label="prevalencia global"); ax[1].set_ylim(-.12, 1.05)
ax[1].set_ylabel("proporción restringida"); ax[1].legend(loc="upper left")
for a in ax:
    a.axvline(b_val, color="k", ls="--", lw=1); a.axvline(b_test, color="k", ls="--", lw=1)
ax[0].text(b_val - .1, ax[0].get_ylim()[1] * .92, "train | val", ha="right", fontsize=8); ax[0].text(b_test - .1, ax[0].get_ylim()[1] * .92, "val | test", ha="right", fontsize=8)
ax[1].set_xticks(x); ax[1].set_xticklabels(lab, rotation=60, ha="right", fontsize=8)
fig.suptitle("Eventos y proporción restringida por mes (desde 2025-01; líneas = límites de partición)")
savefig("temporal_mensual")
print(mm.assign(prev=mm.prev.round(2)).T.to_string())
""")
code("""
# ¿2025-07 es carga masiva? Registros compartiendo fecha / tramo / tipo
j = df[df.mes == "2025-07"]
fd = j.fecha_evento.value_counts()
print(f"2025-07: {len(j)} filas ({len(j)/len(df):.1%} del total), {j[TARGET].sum()} positivos ({j[TARGET].mean():.1%}); fechas distintas: {fd.size}")
print("filas en los 4 días con más registros:", int(fd.head(4).sum()), "->", fd.head(4).to_dict())
print("tipos:", j.tipo_de_evento.value_counts().head(4).to_dict()); print("provincias:", j.provincia.value_counts().head(4).to_dict())
print("tramos distintos:", j.tramo.nunique(), "de", len(j), "(nulos:", int(j.tramo.isna().sum()), ")")
print("prevalencia fuera de 2025-07:", round(df[df.mes != "2025-07"][TARGET].mean(), 3))
dpd = df.groupby(DATE_COL).size()
print("días con >=8 registros:", dpd[dpd >= 8].to_dict())
# prevalencia por trimestre
q = df[df.fecha >= "2025-01-01"].assign(trim=lambda d: d.fecha.dt.to_period("Q")).groupby("trim")[TARGET].agg(n="size", k="sum", prev="mean")
q["IC95%"] = [f"{a:.2f}-{b:.2f}" for a, b in zip(*wilson(q.k, q.n))]
display(q.round(3))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
fd25 = j.groupby(DATE_COL).size()
ax[0].bar(range(len(fd25)), fd25.values, color="#9d755d"); ax[0].set_xticks(range(len(fd25))); ax[0].set_xticklabels([d[-2:] for d in fd25.index], fontsize=8)
ax[0].set_xlabel("día de 2025-07"); ax[0].set_ylabel("eventos"); ax[0].set_title("2025-07: eventos por día")
sin = df[df.mes != "2025-07"]; con = df
tt = pd.DataFrame({"con 2025-07": con.groupby("particion")[TARGET].mean(), "sin 2025-07": sin.groupby("particion")[TARGET].mean()}).loc[["train", "val", "test"]]
tt.plot.bar(ax=ax[1], color=["#bab0ac", "#4c78a8"], rot=0); ax[1].set_title("Prevalencia por partición con y sin 2025-07"); ax[1].set_ylabel("prevalencia")
savefig("temporal_2025_07")
display(tt.round(3))
""")
md("@@S3@@")

# 4 -------------------------------------------------------------------------------------------
md("## 4. Categóricas")
code("""
RARE = 5
def tasa(col, d=df):
    t = d.groupby(col)[TARGET].agg(n="size", k="sum", prev="mean")
    t["lo"], t["hi"] = wilson(t.k, t.n); return t.sort_values("n", ascending=False)
t_tipo = tasa("tipo_de_evento")
print("tipos de evento:", len(t_tipo), "| con < 5 filas:", int((t_tipo.n < RARE).sum()), "| top-5 cubren", f"{t_tipo.n.head(5).sum()/len(df):.1%}")
display(t_tipo.round(3).head(12))
def plot_rate(t, title, name, top=None, figsize=(9, 5)):
    t = t.head(top) if top else t
    t = t.iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=figsize, sharey=True, gridspec_kw={"width_ratios": [1, 1.3]})
    ax[0].barh(t.index.astype(str), t.n, color="#9d755d"); ax[0].set_xlabel("filas (n)")
    ax[1].errorbar(t.prev, range(len(t)), xerr=[t.prev - t.lo, t.hi - t.prev], fmt="o", color=COL[1], ecolor="#e4575666")
    ax[1].axvline(df[TARGET].mean(), color="k", ls=":", lw=1); ax[1].set_xlabel("proporción restringida (IC95% Wilson)"); ax[1].set_xlim(-.02, 1.02)
    fig.suptitle(title); savefig(name)
plot_rate(t_tipo, "tipo_de_evento: n y tasa restringida (punteada = global)", "cat_tipo_de_evento", top=15, figsize=(10, 6))
""")
code("""
t_prov = tasa("provincia"); t_zon = tasa("zonal")
print("provincias:", len(t_prov), "| con < 5 filas:", int((t_prov.n < RARE).sum()), "| zonales:", len(t_zon))
display(t_prov.round(3).head(10)); display(t_zon.sort_index().round(3))
plot_rate(t_prov, "provincia: n y tasa restringida", "cat_provincia", top=18, figsize=(10, 6.5))
plot_rate(t_zon.sort_index(ascending=False), "zonal: n y tasa restringida", "cat_zonal", figsize=(9, 3.6))
print("categorías raras (<5 filas) en tipo:", t_tipo[t_tipo.n < RARE].index.tolist())
print("provincias raras:", t_prov[t_prov.n < RARE].index.tolist())
# composición por partición: ¿cambia el mix de tipos?
mix = pd.crosstab(df.tipo_de_evento, df.particion, normalize="columns")[["train", "val", "test"]]
display((mix.assign(max=mix.max(axis=1)).sort_values("max", ascending=False).drop(columns="max").head(8) * 100).round(1))
# categorías vistas en test y ausentes en train
for c in CAT_FEATURES:
    nuevo = set(parts["test"][c]) - set(parts["train"][c]); print(f"{c}: categorías en test no vistas en train:", sorted(nuevo) or "ninguna", f"({parts['test'][c].isin(nuevo).sum()} filas)")
""")
md("@@S4@@")

# 5 -------------------------------------------------------------------------------------------
md("## 5. Numéricas: `distancia_afectacion_m`, `lon`, `lat`")
code("""
d = df.distancia_afectacion_m
print(d.describe(percentiles=[.05, .25, .5, .75, .95, .99]).round(1).to_string())
print("distancia = 0 o negativa:", int((d <= 0).sum()), "| > 1000 m:", int((d > 1000).sum()), "| max:", d.max())
print(df.groupby(TARGET).distancia_afectacion_m.describe(percentiles=[.25, .5, .75]).round(1))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
bins = np.linspace(0, np.log10(d.max()) , 22)
for c in (0, 1): ax[0].hist(np.log10(d[df[TARGET] == c].dropna()), bins=bins, alpha=.6, color=COL[c], density=True, label=["normal", "restringida"][c])
ax[0].set_xlabel("log10(distancia_afectacion_m)"); ax[0].set_ylabel("densidad"); ax[0].legend(); ax[0].set_title("Distribución por clase")
ax[1].boxplot([np.log10(d[df[TARGET] == c].dropna()) for c in (0, 1)], tick_labels=["normal", "restringida"], patch_artist=True, boxprops=dict(facecolor="#dddddd"))
ax[1].set_ylabel("log10(m)"); ax[1].set_title("Boxplot en escala log")
dq = pd.qcut(d, 5, duplicates="drop"); tq = df.groupby(dq, observed=True)[TARGET].agg(n="size", k="sum", prev="mean")
ax[2].plot(range(len(tq)), tq.prev, "o-", color=COL[1]); ax[2].set_xticks(range(len(tq))); ax[2].set_xticklabels([f"{i.left:.0f}-{i.right:.0f}" for i in tq.index], fontsize=7)
ax[2].set_xlabel("quintil de distancia (m)"); ax[2].set_ylabel("proporción restringida"); ax[2].set_title("Tasa por quintil (faltantes excluidos)")
savefig("num_distancia")
display(tq.round(3))
from scipy.stats import mannwhitneyu
a, b = d[df[TARGET] == 1].dropna(), d[df[TARGET] == 0].dropna()
print("Mann-Whitney (todo el dataset, solo descriptivo): AUC =", round(mannwhitneyu(a, b).statistic / (len(a) * len(b)), 3), "p =", round(mannwhitneyu(a, b).pvalue, 4))
""")
code("""
print(df[["lon", "lat"]].describe().round(3).to_string())
print("lat < -5 (ecuador continental va aprox. de -5.1 a 1.5):", df[df.lat < -5.2][["objectid", DATE_COL, "provincia", "lon", "lat", TARGET]].to_string())
print("lon fuera de [-81.1, -75.1]:", int(((df.lon < -81.1) | (df.lon > -75.1)).sum()))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ok = df[(df.lat > -6) & (df.lat < 2)]
for i, c in enumerate(["lon", "lat"]):
    for k in (0, 1): ax[i].hist(ok[ok[TARGET] == k][c], bins=25, alpha=.6, color=COL[k], density=True, label=["normal", "restringida"][k])
    ax[i].set_xlabel(c); ax[i].set_ylabel("densidad")
ax[0].legend(); fig.suptitle("lon y lat por clase (sin las coordenadas fuera de Ecuador)")
savefig("num_lonlat")
""")
md("@@S5@@")

# 6 -------------------------------------------------------------------------------------------
md("## 6. Espacial (scatter lon/lat, sin mapa base)")
code("""
g = df[(df.lat > -6) & (df.lat < 2)].dropna(subset=["lon", "lat"])
print("puntos graficados:", len(g), "de", len(df), "(excluidos: sin coordenada o fuera de Ecuador:", len(df) - len(g), ")")
fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
for k in (0, 1): ax[0].scatter(g[g[TARGET] == k].lon, g[g[TARGET] == k].lat, s=[14, 30][k], alpha=[.35, .85][k], color=COL[k], label=["normal", "restringida"][k], edgecolor="none")
ax[0].legend(); ax[0].set_title("Todo el dataset por clase")
for p in ("train", "val", "test"):
    s = g[g.particion == p]; ax[1].scatter(s.lon, s.lat, s=14, alpha=.5, color=PCOL[p], label=f"{p} (n={len(s)})", edgecolor="none")
ax[1].legend(); ax[1].set_title("Por partición")
for a in ax: a.set_xlabel("lon"); a.set_ylabel("lat"); a.set_aspect("equal")
savefig("espacial_scatter")
# tasa por celda de ~0.5 grados (solo celdas con n>=10)
g = g.assign(cx=(g.lon // .5) * .5, cy=(g.lat // .5) * .5)
cel = g.groupby(["cx", "cy"])[TARGET].agg(n="size", k="sum", prev="mean"); cel = cel[cel.n >= 10].sort_values("prev", ascending=False)
print("celdas 0.5° con n>=10:", len(cel)); display(cel.round(3).head(6)); display(cel.round(3).tail(3))
print("desviación estándar de lon/lat por partición:", g.groupby("particion")[["lon", "lat"]].std().round(2).to_dict("index"))
""")
md("@@S6@@")

# 7 -------------------------------------------------------------------------------------------
md("""
## 7. Asociación con el objetivo (SOLO train; val solo para estabilidad)

Cramér's V con corrección de sesgo (Bergsma 2013) y p-valor de permutación (2000 permutaciones de la etiqueta).
Las numéricas y el mes se discretizan en cuartiles/estaciones, usando cortes calculados **en train**. Test no se toca.
""")
code("""
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import roc_auc_score
tr, va = parts["train"].copy(), parts["val"].copy()
rng = np.random.default_rng(42)

def cramers_v(x, y):
    ct = pd.crosstab(x, y); n = ct.values.sum(); r, k = ct.shape
    if r < 2 or k < 2: return np.nan
    chi2 = chi2_contingency(ct, correction=False)[0]; phi2 = chi2 / n
    phi2c = max(0, phi2 - (k - 1) * (r - 1) / (n - 1)); rc, kc = r - (r - 1)**2 / (n - 1), k - (k - 1)**2 / (n - 1)
    return float(np.sqrt(phi2c / max(1e-12, min(kc - 1, rc - 1))))

def perm_p(x, y, v, B=2000):
    y = np.asarray(y); xs = np.asarray(x)
    vs = [cramers_v(xs, rng.permutation(y)) for _ in range(B)]
    return (1 + np.sum(np.array(vs) >= v)) / (B + 1)

# discretizaciones con cortes de train
q_d = tr.distancia_afectacion_m.quantile([.25, .5, .75]).values
def discret(d):
    o = pd.DataFrame(index=d.index)
    o["distancia (cuartiles train)"] = pd.cut(d.distancia_afectacion_m, [-np.inf, *q_d, np.inf]).astype(str).where(d.distancia_afectacion_m.notna(), "faltante")
    o["lon_faltante"] = d.lon.isna().astype(str)
    o["mes"] = pd.to_datetime(d[DATE_COL]).dt.month.astype(str)
    o["temporada_lluviosa"] = pd.to_datetime(d[DATE_COL]).dt.month.isin([1, 2, 3, 4, 5]).astype(str)
    o["dia_semana"] = pd.to_datetime(d[DATE_COL]).dt.dayofweek.astype(str)
    return o
Xtr = pd.concat([tr[CAT_FEATURES].astype(str), discret(tr)], axis=1); Xva = pd.concat([va[CAT_FEATURES].astype(str), discret(va)], axis=1)
ytr, yva = tr[TARGET].values, va[TARGET].values
rows = []
for c in Xtr.columns:
    v_tr, v_va = cramers_v(Xtr[c], ytr), cramers_v(Xva[c], yva)
    rows.append({"feature": c, "niveles_train": Xtr[c].nunique(), "V_train": v_tr, "p_perm_train": perm_p(Xtr[c], ytr, v_tr), "V_val": v_va})
assoc = pd.DataFrame(rows).sort_values("V_train", ascending=False).reset_index(drop=True)
display(assoc.round(3))
# AUC univariada de numéricas (train y val), signo a favor de la dirección en train
au = []
for c in NUM_FEATURES:
    a_tr = roc_auc_score(ytr[tr[c].notna()], tr[c].dropna()); a_va = roc_auc_score(yva[va[c].notna()], va[c].dropna())
    au.append({"feature": c, "AUC_train": a_tr, "AUC_val": a_va, "misma dirección": (a_tr - .5) * (a_va - .5) > 0})
display(pd.DataFrame(au).round(3))
""")
code("""
# Estabilidad: tasa por categoría train vs val (categorías con n>=5 en ambas)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
est = []
for a_, c in zip(ax, CAT_FEATURES):
    ttr = tr.groupby(c)[TARGET].agg(n="size", p="mean"); tva = va.groupby(c)[TARGET].agg(n="size", p="mean")
    m = ttr.join(tva, lsuffix="_tr", rsuffix="_va", how="inner"); m = m[(m.n_tr >= 5) & (m.n_va >= 5)]
    rho = spearmanr(m.p_tr, m.p_va).statistic if len(m) >= 4 else np.nan
    est.append({"feature": c, "categorías comparables": len(m), "filas val cubiertas": int(m.n_va.sum()), "Spearman tasa train~val": rho})
    a_.scatter(m.p_tr, m.p_va, s=m.n_tr + m.n_va, alpha=.6, color="#4c78a8")
    for i, r in m.iterrows(): a_.annotate(str(i)[:14], (r.p_tr, r.p_va), fontsize=6)
    lim = max(m.p_tr.max(), m.p_va.max()) * 1.1 if len(m) else 1; a_.plot([0, lim], [0, lim], "k:", lw=1)
    a_.set_xlabel("tasa restringida en train"); a_.set_ylabel("tasa en val"); a_.set_title(f"{c} (rho={rho:.2f}, {len(m)} cat.)")
savefig("asociacion_estabilidad")
display(pd.DataFrame(est).round(3))
# tasa por categoría (train) con IC: solo las categorías con n>=15
top = tr.groupby("tipo_de_evento")[TARGET].agg(n="size", k="sum", prev="mean"); top = top[top.n >= 15].sort_values("prev", ascending=False)
top["val_n"] = va.groupby("tipo_de_evento").size().reindex(top.index).fillna(0).astype(int)
top["val_prev"] = va.groupby("tipo_de_evento")[TARGET].mean().reindex(top.index)
print("tipo_de_evento (n>=15 en train): tasa en train vs val"); display(top.round(3))
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.barh(assoc.feature[::-1], assoc.V_train[::-1], color="#4c78a8", label="train"); ax.barh(np.arange(len(assoc)) - .0, 0, color="none")
ax.scatter(assoc.V_val[::-1], range(len(assoc)), color="#f58518", zorder=3, label="val"); ax.set_xlabel("Cramér's V (corregido)"); ax.legend(); ax.set_title("Asociación con el objetivo (barras: train; puntos: val)")
savefig("asociacion_cramers_v")
""")
md("@@S7@@")

# 8 -------------------------------------------------------------------------------------------
md("@@S8@@")


def build(texts):
    cells = []
    for i, (kind, src) in enumerate(CELLS):
        if src.startswith("@@S") and src.endswith("@@"):
            src = texts[src.strip("@")] 
        c = {"cell_type": kind, "id": f"eda{i:03d}", "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    if "--script" in sys.argv:
        print("\n\n".join(s for k, s in CELLS if k == "code"))
        return
    from src.eda_text import TEXTS
    NB.parent.mkdir(exist_ok=True)
    NB.write_text(json.dumps(build(TEXTS), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("escrito", NB)


if __name__ == "__main__":
    main()
