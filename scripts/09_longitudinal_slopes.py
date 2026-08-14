#!/usr/bin/env python3
"""
bio_bci — Script 09: Construcción de features longitudinales (slopes) de biomarcadores
de plasma desde FNIHBC_BLOOD_BIOMARKER_TRAJECTORIES.

Objetivo: para cada RID y cada biomarcador, estimar el SLOPE (pendiente por año) y el
INTERCEPT (nivel) vía regresión lineal por sujeto (OLS). Guardar CSV wide con:
  RID, biomarker_*_intercept, biomarker_*_slope, n_visits, span_years

Salida: results/09_trajectory_slopes.csv + log.

Regla del proyecto: no volcar data al chat; solo resumen. Uso con el venv bci_env.
"""
import os, sys, logging
import numpy as np
import pandas as pd

BASE = "/home/ivan/papers/bio_bci"
DATA = os.path.join(BASE, "data")
RES  = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(RES, "09_trajectory_slopes.log"),
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
)
def log(m):
    logging.info(m); print(m)

def ols_slope_intercept(time_years, values):
    """OLS slope (per year) and intercept. Returns (slope, intercept, n_points).
    time_years: np.array, values: np.array. Requires >=2 points and >0 time span."""
    t = np.asarray(time_years, float)
    v = np.asarray(values, float)
    mask = np.isfinite(t) & np.isfinite(v)
    t, v = t[mask], v[mask]
    n = len(t)
    if n < 2:
        return np.nan, np.nan, n
    span = (t.max() - t.min())
    if span <= 0:
        return np.nan, np.nan, n
    slope, intercept = np.polyfit(t, v, 1)
    return float(slope), float(intercept), n

def main():
    path = os.path.join(DATA, "ADNI", "FNIHBC_BLOOD_BIOMARKER_TRAJECTORIES_01Aug2026.csv")
    if not os.path.exists(path):
        log(f"ERROR: no existe {path}"); sys.exit(1)

    df = pd.read_csv(path)
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df["TESTVALUE"] = pd.to_numeric(df["TESTVALUE"], errors="coerce")

    # Drop rows without a usable date (time-to-event needs it)
    n_before = len(df)
    df = df.dropna(subset=["EXAMDATE", "TESTVALUE"])
    log(f"Filas: {n_before} -> {len(df)} tras dropna(EXAMDATE, TESTVALUE)")

    # --- CONTROL DE FUGA TEMPORAL ---
    # Cargar cohorte para conocer la fecha de conversión de cada MCI. El slope de un
    # conversor debe estimarse SOLO con visitas ANTERIORES a la conversión; usar
    # visitas posteriores (cuando ya es AD) inflaría la pendiente artificialmente.
    coh = pd.read_csv(os.path.join(BASE, "data", "adni_cohort.csv"))
    coh["baseline_date"] = pd.to_datetime(coh["baseline_date"], errors="coerce")
    # fecha de conversión = baseline + time_to_conversion (si convirtió)
    conv = coh[coh["outcome_conversion"] == 1].copy()
    conv["conv_date"] = conv["baseline_date"] + pd.to_timedelta(
        conv["time_to_conversion_years"] * 365.25, unit="D")
    conv_map = dict(zip(conv["RID"], conv["conv_date"]))  # RID -> fecha de conversión

    cevt = df["RID"].map(conv_map)
    df["is_post_conversion"] = cevt.notna() & (df["EXAMDATE"] >= cevt)
    n_drop = int(df["is_post_conversion"].sum())
    df = df[~df["is_post_conversion"]]
    log(f"Visitas post-conversión descartadas para estimar slope: {n_drop} "
        f"(conversores: {len(conv_map)})")


    # time in years from each subject's first visit
    df["time_years"] = (df["EXAMDATE"] - df.groupby("RID")["EXAMDATE"].transform("min")).dt.days / 365.25

    # Canonical biomarker key: prefer PLASMA_BIOMARKER (already normalized, e.g.
    # C2N_plasma_Abeta40). Fall back to TESTNAME if missing.
    if "PLASMA_BIOMARKER" in df.columns:
        df["biomarker_raw"] = df["PLASMA_BIOMARKER"].astype(str).str.strip()
    else:
        df["biomarker_raw"] = df["TESTNAME"].astype(str).str.strip()
    df["biomarker_raw"] = df["biomarker_raw"].replace({"nan": "NA", "None": "NA"})
    df = df[df["biomarker_raw"] != "NA"]

    # Separate assay platforms: different scales must NOT be pooled into one slope.
    # Prefix the canonical biomarker with the (normalized) assay platform.
    df["assay"] = df["ASSAYPLATFORM"].astype(str).str.strip().replace({"nan": "NA"})
    df["biomarker"] = df["assay"] + "::" + df["biomarker_raw"]

    log(f"Total filas: {len(df)} | RIDs: {df.RID.nunique()} | biomarcadores: {sorted(df.biomarker.unique())}")

    # summary of visits per subject per biomarker
    visits = df.groupby(["RID", "biomarker"]).size().reset_index(name="n_visits")
    log("\nVisitas (n_visits) por RID/biomarcador:")
    log(visits.groupby("biomarker")["n_visits"].agg(["count", "median", "max"]).to_string())

    rows = []
    for (rid, bm), grp in df.groupby(["RID", "biomarker"]):
        slope, intercept, n = ols_slope_intercept(grp["time_years"].values, grp["TESTVALUE"].values)
        span = (grp["time_years"].max() - grp["time_years"].min())
        rows.append({
            "RID": rid, "biomarker": bm,
            f"{bm}_intercept": intercept, f"{bm}_slope": slope,
            "n_visits": n, "span_years": span,
        })

    if not rows:
        log("No se generaron slopes"); sys.exit(1)

    wide = pd.DataFrame(rows)
    # simpler robust pivot: collect dictionaries, one row per RID
    rec = {}
    for _, r in wide.iterrows():
        rid, bm = r["RID"], r["biomarker"]
        rec.setdefault(rid, {"RID": rid})
        rec[rid][f"{bm}_intercept"] = r[f"{bm}_intercept"]
        rec[rid][f"{bm}_slope"] = r[f"{bm}_slope"]
        rec[rid].setdefault(f"{bm}_n_visits", r["n_visits"])
        rec[rid].setdefault(f"{bm}_span_years", r["span_years"])

    out = pd.DataFrame(list(rec.values()))
    out = out.sort_values("RID").reset_index(drop=True)

    outpath = os.path.join(RES, "09_trajectory_slopes.csv")
    out.to_csv(outpath, index=False)
    log(f"\nGuardado: {outpath}")
    log(f"RIDs con slopes: {len(out)}")
    log(f"\nColumnas: {list(out.columns)}")
    log("\nPreview (5 filas x 12 cols):")
    log(out.head(5).to_string())
    log("\nDONE")

if __name__ == "__main__":
    main()
