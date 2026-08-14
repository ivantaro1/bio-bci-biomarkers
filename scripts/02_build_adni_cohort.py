"""
Script 02: Construcción de cohorte ADNI tidy (bioquímico -> neurodegeneración)
=============================================================================
Junta en adni_cohort.csv (1 fila = sujeto baseline):
  - Outcome de conversión: derivado de DXSUM (diag por visita).
  - Features biomarcadores baseline: FNIH (plasma: Abeta42/40, ptau217,
    ptau181, NfL, GFAP), UPENNBIOMK_MASTER (CSF Abeta/tau/ptau, BD estimado),
    C2N (ptau217, ratio).
  - Demografía: PTDEMOG / ADSP_PHC_DEMODX (edad, sexo, educación, raza, APOE).

Reglas del proyecto: output a archivo; resumen corto en chat; 1 fila = baseline.
Outcome = conversión futura (sin fuga temporal: features = baseline, outcome posterior).

Uso:
  python3 scripts/02_build_adni_cohort.py
"""
import os, sys, glob, logging
import pandas as pd
import numpy as np

LOG = "results/02_build_adni_cohort.log"
os.makedirs("results", exist_ok=True)
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
def log(msg):
    print(msg); logging.info(msg)

ADNI = "data/ADNI"
DIAG = f"{ADNI}/diagnostico"

def find(name_hint):
    hits = glob.glob(f"{ADNI}/**/*{name_hint}*", recursive=True)
    hits += glob.glob(f"{ADNI}/{name_hint}*")
    seen = set()
    for h in hits:
        if h.lower().endswith(".csv") and h not in seen:
            seen.add(h)
    return sorted(seen)

def p(cols, *names):
    for n in names:
        if n in cols: return n
    return None

# ── 1) OUTCOME: DXSUM ─────────────────────────────────────────────────────
dxsum = None
for h in find("DXSUM_01Aug2026"):
    dxsum = pd.read_csv(h, dtype={"RID":str})
    log(f"DXSUM: {h} -> {len(dxsum)} filas")
if dxsum is None:
    log("FALTA DXSUM"); sys.exit(1)

dx = dxsum[["RID","VISCODE2","EXAMDATE","DIAGNOSIS"]].copy()
dx["EXAMDATE"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
dx["DIAGNOSIS"] = pd.to_numeric(dx["DIAGNOSIS"], errors="coerce")
dx = dx.dropna(subset=["DIAGNOSIS","EXAMDATE"])
# mapear diagnostico: 1=CN, 2=MCI, 3=AD
dx["dx_label"] = np.select([dx["DIAGNOSIS"]==1, dx["DIAGNOSIS"]==2, dx["DIAGNOSIS"]==3],
                          ["CN","MCI","AD"], default="OTHER")
dx = dx.sort_values(["RID","EXAMDATE"])

# Baseline = primera visita con diagnostico valido por RID
base_idx = dx.groupby("RID")["EXAMDATE"].idxmin()
base = dx.loc[base_idx, ["RID","EXAMDATE","DIAGNOSIS","dx_label"]].rename(
    columns={"EXAMDATE":"baseline_date","DIAGNOSIS":"diag_num_baseline","dx_label":"diagnosis_baseline"})

# Conversión: para RID cuyo baseline es MCI, ver si luego hay visita AD
adt = dx[dx["dx_label"]=="AD"].groupby("RID")["EXAMDATE"].min().rename("ad_date")
out = base.merge(adt, left_on="RID", right_index=True, how="left")
out["outcome_conversion"] = np.where((out["diagnosis_baseline"]=="MCI") & out["ad_date"].notna(), 1,
                             np.where(out["diagnosis_baseline"]=="MCI", 0, np.nan))
out["time_to_conversion_years"] = np.where(
    out["outcome_conversion"]==1,
    (out["ad_date"]-out["baseline_date"]).dt.days/365.25, np.nan)
# censura: ultima visita para MCI no conversos
last_date = dx.groupby("RID")["EXAMDATE"].max().rename("last_date")
out = out.merge(last_date, left_on="RID", right_index=True, how="left")
out["time_to_censor_years"] = np.where(
    (out["diagnosis_baseline"]=="MCI") & (out["outcome_conversion"]==0),
    (out["last_date"]-out["baseline_date"]).dt.days/365.25, np.nan)

# ── 2) DEMOGRAFÍA ─────────────────────────────────────────────────────────
demo = None
for h in find("ADSP_PHC_DEMODX"):
    demo = pd.read_csv(h, dtype={"RID":str})
    log(f"DEMODX: {h} -> {len(demo)} filas")
if demo is None:
    log("FALTA ADSP_PHC_DEMODX"); sys.exit(1)
demo = demo.sort_values(["RID","EXAMDATE"]).drop_duplicates("RID", keep="first")
demo = demo[["RID","PHC_Sex","PHC_Race","PHC_Ethnicity","PHC_Education","PHC_Age_Diagnosis"]]
demo["sex"] = demo["PHC_Sex"]
demo["education"] = pd.to_numeric(demo["PHC_Education"], errors="coerce")
demo["age"] = pd.to_numeric(demo["PHC_Age_Diagnosis"], errors="coerce")
demo["race"] = demo["PHC_Race"]
demo["ethnicity"] = demo["PHC_Ethnicity"]
demo = demo.drop(columns=["PHC_Sex","PHC_Race","PHC_Ethnicity","PHC_Education","PHC_Age_Diagnosis"])

# ── 3) FEATURES: FNIH (long -> wide, baseline) ─────────────────────────────
fnih = None
for h in find("FNIHBC_BLOOD_BIOMARKER_TRAJECTORIES"):
    fnih = pd.read_csv(h, dtype={"RID":str})
    log(f"FNIH: {h} -> {len(fnih)} filas")
if fnih is None:
    log("FALTA FNIH"); sys.exit(1)

# name -> columna estandar
PLATFORM_PREF = {"Roche":1,"QX":2,"C2N":3,"Fuji":4,"Janssen":5,"AlzPath":6}
def fnih_map(name):
    name = str(name).strip().replace(" ","_")
    if name.endswith("_plasma_Abeta40"):      base,plat = "plasma_abeta40", name.split("_")[0]
    elif name.endswith("_plasma_Abeta42"):    base,plat = "plasma_abeta42", name.split("_")[0]
    elif name.endswith("_plasma_Abeta42_Abeta40"): base,plat = "plasma_abeta_ratio", name.split("_")[0]
    elif name.endswith("_plasma_ptau217"):    base,plat = "plasma_ptau217", name.split("_")[0]
    elif name.endswith("_plasma_nptau217"):   base,plat = "plasma_nptau217", name.split("_")[0]
    elif name.endswith("_plasma_ptau217_ratio"): base,plat = "plasma_ptau217_ratio", name.split("_")[0]
    elif name.endswith("_plasma_GFAP"):       base,plat = "plasma_gfap", name.split("_")[0]
    elif name.endswith("_plasma_NfL"):        base,plat = "plasma_nfl", name.split("_")[0]
    elif name.endswith("_plasma_ptau181"):    base,plat = "plasma_ptau181", name.split("_")[0]
    else: return None
    return base, PLATFORM_PREF.get(plat, 99), plat

fn = fnih.copy()
fn["EXAMDATE"] = pd.to_datetime(fn["EXAMDATE"], errors="coerce")
fn = fn.dropna(subset=["EXAMDATE"])
fn = fn.dropna(subset=["TESTVALUE","PLASMA_BIOMARKER"])
info = fn["PLASMA_BIOMARKER"].apply(fnih_map)
fn["base_col"] = info.apply(lambda t: t[0] if t else None)
fn["plat_pref"] = info.apply(lambda t: t[1] if t else 99)
fn = fn.dropna(subset=["base_col"])
fn["TESTVALUE"] = pd.to_numeric(fn["TESTVALUE"], errors="coerce")
fn = fn.dropna(subset=["TESTVALUE"])

# baseline: primera fecha con biomarcador por RID
fn = fn.sort_values(["RID","EXAMDATE"])
fnb = fn.drop_duplicates(["RID","base_col"], keep="first")  # 1er valor por RID+variable (plataforma preferida es la primera por orden? no)
# Elegir plataforma preferida: agrupar por RID+base_col, tomar menor plat_pref de la primera fecha
fnb = fn.sort_values(["RID","base_col","plat_pref","EXAMDATE"]).drop_duplicates(["RID","base_col"], keep="first")
wide = fnb.pivot_table(index="RID", columns="base_col", values="TESTVALUE", aggfunc="first").reset_index()
# solo columnas que usaremos (evitar ruido)
keep = [c for c in ["plasma_abeta40","plasma_abeta42","plasma_abeta_ratio","plasma_ptau217",
                    "plasma_nptau217","plasma_ptau217_ratio","plasma_gfap","plasma_nfl","plasma_ptau181"] if c in wide.columns]
wide = wide[["RID"]+keep]

# ── 4) UPENNBIOMK_MASTER: CSF abeta/tau/ptau (secundario) ────────────────
upenn = None
for h in find("UPENNBIOMK_MASTER"):
    upenn = pd.read_csv(h, dtype={"RID":str})
    log(f"UPENNBIOMK: {h} -> {len(upenn)} filas")
csf = None
if upenn is not None:
    u = upenn[upenn["BATCH"]=="MEDIAN"][["RID","VISCODE","ABETA","TAU","PTAU"]].copy()
    u["ABETA"] = pd.to_numeric(u["ABETA"], errors="coerce")
    u["TAU"]   = pd.to_numeric(u["TAU"],   errors="coerce")
    u["PTAU"]  = pd.to_numeric(u["PTAU"],  errors="coerce")
    u = u.drop_duplicates("RID", keep="first")
    csf = u.rename(columns={"ABETA":"csf_abeta","TAU":"csf_ttau","PTAU":"csf_ptau"})[["RID","csf_abeta","csf_ttau","csf_ptau"]]

# ── 5) APOE desde C2N (si disponible) ─────────────────────────────────────
apoe = None
for h in find("C2N_PRECIVITYAD2_PLASMA"):
    c2n = pd.read_csv(h, dtype={"RID":str})
    c2n = c2n[["RID","APOE_C2N"]].drop_duplicates("RID")
    # convertir APOE_C2N (p.ej "e3/e4") a numero de alelos e4
    def e4count(s):
        s = str(s)
        return s.lower().count("e4") if "e4" in s.lower() else (np.nan if s in ("nan","None","") else 0)
    c2n["apoe4"] = c2n["APOE_C2N"].apply(e4count)
    c2n = c2n[["RID","APOE_C2N","apoe4"]]
    apoe = c2n
    log(f"C2N APOE: {len(c2n)} filas")

# ── 6) PLASMA adicional: UPENN_MSMS (ABETA42/40) + FUJIREBIO ─────────────
plasma_ms = None
for h in find("UPENNMSMSABETA2"):
    m = pd.read_csv(h, dtype={"RID":str})
    m["EXAMDATE"] = pd.to_datetime(m["EXAMDATE"], errors="coerce")
    m = m.dropna(subset=["EXAMDATE"])
    m = m.sort_values(["RID","EXAMDATE"]).drop_duplicates("RID", keep="first")
    for c in ["ABETA42","ABETA40"]:
        m[c]=pd.to_numeric(m[c], errors="coerce")
    m = m.rename(columns={"ABETA42":"plasma_abeta42_ms","ABETA40":"plasma_abeta40_ms"})
    plasma_ms = m[["RID","plasma_abeta42_ms","plasma_abeta40_ms"]]
    log(f"UPENNMSMS2: plasma ABETA42/40 -> {len(plasma_ms)} RIDs")

# ── MERGE ─────────────────────────────────────────────────────────────────
cohort = base[["RID","diagnosis_baseline","baseline_date"]]
cohort = cohort.merge(out[["RID","outcome_conversion","time_to_conversion_years","time_to_censor_years"]],
                      on="RID", how="left")
cohort = cohort.merge(demo, on="RID", how="left")
cohort = cohort.merge(wide, on="RID", how="left")
if csf is not None: cohort = cohort.merge(csf, on="RID", how="left")
if apoe is not None: cohort = cohort.merge(apoe, on="RID", how="left")
if plasma_ms is not None: cohort = cohort.merge(plasma_ms, on="RID", how="left")

out_csv = "data/adni_cohort.csv"
cohort.to_csv(out_csv, index=False)
log(f"\nCOHORTE GUARDADA: {out_csv} ({len(cohort)} sujetos)")

# ── RESUMEN / CONTROL DE CALIDAD (a log y chat corto) ─────────────────────
log("\n=== Resumen cohorte ===")
log(cohort["diagnosis_baseline"].value_counts().to_string())
log("\n=== Conversión (solo baseline MCI) ===")
conv = cohort[cohort["diagnosis_baseline"]=="MCI"]
log(f"MCI al baseline: {len(conv)}")
if len(conv):
    log(conv["outcome_conversion"].value_counts().to_string())
    log(f"Tiempo medio a conversión: {conv['time_to_conversion_years'].mean():.2f} años (n={conv['outcome_conversion'].sum()})")
log("\n=== Missing % por feature ===")
feat_cols = ["age","sex","education","apoe4","plasma_abeta42","plasma_abeta40","plasma_abeta_ratio",
             "plasma_ptau217","plasma_ptau181","plasma_gfap","plasma_nfl","csf_abeta","csf_ptau",
             "plasma_abeta42_ms","plasma_abeta40_ms"]
for c in feat_cols:
    if c in cohort.columns:
        log(f"  {c}: {cohort[c].isna().mean()*100:.1f}% missing")

# verificación de fuga: baseline de features <= baseline dx
log("\nListo. Verificar fuga temporal en 03 (features baseline = antes de outcome).")
