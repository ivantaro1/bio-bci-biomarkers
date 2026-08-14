"""
Script 04: Análisis de supervivencia — conversión MCI->AD (time-to-event)
========================================================================
Complementa la clasificación binaria de 03 con el análisis estándar en ADNI:
  - Cox PH (multivariable) con HR por biomarcador + demografía.
  - Kaplan-Meier por grupos de riesgo (alto/bajo p-tau217 o CSF status).
  - Verificación de supuesto de proporcionalidad (Schoenfeld).

Entrada: data/adni_cohort.csv (MCI baseline con datos del biomarcador elegido).
Uso:
  python3 scripts/04_survival_conversion.py [--feature_set csf|plasma_moderno]

Salida (a archivo):
  - results/surv_<featureset>_cox_summary.csv   (HR, IC95, p por covariables)
  - results/figures/km_<featureset>.png         (Kaplan-Meier por riesgo)
  - results/04_survival_conversion.log
"""
import os, sys, argparse, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

LOG = "results/04_survival_conversion.log"
os.makedirs("results", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
def log(msg):
    print(msg); logging.info(msg)

DATA = "data/adni_cohort.csv"

def load_feats(feature_set):
    df = pd.read_csv(DATA, dtype={"RID":str})
    df = df[df["diagnosis_baseline"]=="MCI"].copy()
    # tiempo de evento/censura
    df["time"] = df["time_to_conversion_years"].fillna(df["time_to_censor_years"])
    df["event"] = df["outcome_conversion"].astype(int)
    df = df[df["time"].notna() & (df["time"]>0)].copy()
    if feature_set == "csf":
        key, feats, label = "csf_abeta", ["csf_abeta","csf_ptau","csf_ttau","age","sex"], "CSF"
    else:
        key, feats, label = "plasma_ptau217", ["plasma_ptau217","plasma_nfl","plasma_gfap",
                                               "plasma_abeta_ratio","age","sex"], "Plasma"
    feats = [f for f in feats if f in df.columns]
    df = df.dropna(subset=feats+["time","event"])
    # sexo 1/2 -> hombre/mujer
    if "sex" in df.columns:
        df["sex"] = df["sex"].astype(float)
    log(f"[{label}] sujetos MCI con {key}+tiempo: {len(df)} | eventos={df['event'].sum()}")
    return df, feats, key, label

def run_cox(df, feats, key, label, out_name):
    # Estandarizar covariables continuas para HR por +1 SD (interpretable)
    dfx = df.copy()
    std_map = {}
    for c in feats:
        if c == "sex":  # categórica, no estandarizar
            continue
        mu, sd = dfx[c].mean(), dfx[c].std()
        dfx[c+"_sd"] = (dfx[c]-mu)/sd
        std_map[c+"_sd"] = (c, mu, sd)
    feats_sd = [c+"_sd" if c != "sex" else "sex" for c in feats]
    cph = CoxPHFitter()
    cph.fit(dfx[feats_sd+["time","event"]], duration_col="time", event_col="event",
            robust=True)
    # nombres de columnas IC segun version de lifelines
    lo = "exp(coef) lo 95%" if "exp(coef) lo 95%" in cph.summary.columns else "exp(coef) lower 95%"
    hi = "exp(coef) hi 95%" if "exp(coef) hi 95%" in cph.summary.columns else "exp(coef) upper 95%"
    res = cph.summary[["coef","exp(coef)","se(coef)","z","p",lo,hi]].copy()
    res = res.rename(columns={"coef":"log_HR","exp(coef)":"HR",
                              lo:"HR_lo", hi:"HR_hi", "p":"p"})
    # nombre original de covariable + unidad de reporte
    res["variable"] = res.index.map(lambda i: std_map.get(i, (i,None,None))[0])
    res["estandarizada"] = res.index.isin(std_map.keys())
    outp = f"results/surv_{out_name}_cox_summary.csv"
    res.to_csv(outp)
    log(f"\nCox PH ({label}) — HR por +1 SD (continuas) / categórica (sex) — {outp}")
    log("  Covariable            : HR (IC95)        | p")
    for idx, r in res.iterrows():
        unit = " (+1 SD)" if r["estandarizada"] else ""
        log(f"  {r['variable']:22s}{unit:7s}: {r['HR']:.2f} ({r['HR_lo']:.2f}-{r['HR_hi']:.2f}) | p={r['p']:.3g}")
    # proporcionalidad (API lifelines 0.30: sin duration_col/event_col, van en fit)
    try:
        test = cph.check_assumptions(dfx[feats_sd+["time","event"]],
                                     show_plots=False, advice=False)
        log("\n  Supuesto PH (Schoenfeld p<0.05 = violacion):")
        for name, s in test.summary.iterrows():
            log(f"    {name}: p={s['p']:.3f}")
    except Exception as e:
        log(f"  (check_assumptions falló: {e})")
    return cph, res, dfx, feats_sd, std_map

def risk_groups(df, key, cph, feats):
    """Estratificar por mediana del biomarcador clave (uni/bivariable simple)."""
    med = df[key].median()
    df["risk"] = np.where(df[key] > med, "alto", "bajo")
    return df, med

def km_plot(df, key, label, out_name):
    alto = df[df["risk"]=="alto"]
    bajo = df[df["risk"]=="bajo"]
    km = KaplanMeierFitter()
    fig, ax = plt.subplots(figsize=(7,5))
    km.fit(alto["time"], alto["event"], label=f"Alto {key} (n={len(alto)})")
    km.plot_survival_function(ax=ax, ci_show=True)
    km.fit(bajo["time"], bajo["event"], label=f"Bajo {key} (n={len(bajo)})")
    km.plot_survival_function(ax=ax, ci_show=True)
    lr = logrank_test(alto["time"], bajo["time"], alto["event"], bajo["event"])
    ax.set_xlabel("Años desde baseline"); ax.set_ylabel("Prob. sin conversión a AD")
    ax.set_title(f"Kaplan-Meier — {label} (log-rank p={lr.p_value:.3g})")
    ax.legend()
    plt.tight_layout()
    p = f"results/figures/km_{out_name}.png"
    plt.savefig(p, dpi=150); plt.close()
    log(f"  KM guardado: {p} | log-rank p={lr.p_value:.3g} (mediana {key}={df[key].median():.1f})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default="csf", choices=["csf","plasma_moderno"])
    args = ap.parse_args()
    log("="*60); log(f"INICIO 04 supervivencia — {args.feature_set}"); log("="*60)
    df, feats, key, label = load_feats(args.feature_set)
    if len(df) < 60 or df["event"].sum() < 15:
        log(f"ABORTADO: n={len(df)}, eventos={df['event'].sum()} insuficientes")
        sys.exit(1)
    cph, res, dfx, feats_sd, std_map = run_cox(df, feats, key, label, args.feature_set)
    df, med = risk_groups(df, key, None, feats)
    km_plot(df, key, label, args.feature_set)

if __name__ == "__main__":
    main()
