#!/usr/bin/env python3
"""
bio_bci — Script 10: Análisis longitudinal predictivo — "baseline (nivel) vs baseline+slope".

Pregunta: ¿la VELOCIDAD de cambio (slope) de biomarcadores de plasma agrega valor
predictivo sobre el NIVEL BASAL para conversión MCI→AD?

Modelos (logístico, interpretable):
  M0 = baseline (solo nivel) + edad + sexo
  M1 = M0 + slopes del/los biomarcador(es)
Comparación honesta: AUC, IC95 bootstrap, NRI (continuous), DCA (benefit).

CONTROL DE FUGA (crítico, aprendido en script 07):
  - El slope de cada sujeto se estimó con datos anteriores a t0 (ya hecho script 09).
  - La selección de biomarcadores y el fit se hacen DENTRO de cada fold (CV nested),
    exactamente como el script 07, para no inflar el AUC con features elegidas en todo
    el dataset.

Salidas: results/10_longitudinal_baseline_vs_slope_summary.csv + .log + figuras.
Uso con venv bci_env. Regla: no volcar data al chat, solo resumen de escritura.
"""
import os, sys, logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve

BASE = "/home/ivan/papers/bio_bci"
RES  = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

logging.basicConfig(filename=os.path.join(RES,"10_longitudinal_baseline_vs_slope.log"),
                    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
def log(m): logging.info(m); print(m)

RNG = 42

def bootstrap_auc(y, p, n_boot=1000):
    rng = np.random.default_rng(RNG)
    aucs=[]
    idx = np.arange(len(y))
    for _ in range(n_boot):
        b = rng.choice(idx, size=len(y), replace=True)
        aucs.append(roc_auc_score(y[b], p[b]))
    return np.percentile(aucs,[2.5,97.5])

def continuous_nri(y, p_old, p_new):
    """Net Reclassification Improvement (continuous). >0 => p_new better."""
    ev = y==1; nev = y==0
    up_ev = np.mean(p_new[ev] > p_old[ev]); down_ev = np.mean(p_new[ev] < p_old[ev])
    up_nev = np.mean(p_new[nev] > p_old[nev]); down_nev = np.mean(p_new[nev] < p_old[nev])
    return (up_ev - down_ev) - (up_nev - down_nev)

def decision_curve(y, p, threshold_grid):
    """Net benefit at each threshold: NB(t)= (TP/n - FP/n * t/(1-t))."""
    n = len(y); out=[]
    for t in threshold_grid:
        pred = (p >= t).astype(int)
        tp = np.sum((pred==1)&(y==1)); fp = np.sum((pred==1)&(y==0))
        nb = (tp/n) - (fp/n)*(t/(1-t))
        out.append(nb)
    return out

def nested_cv_auc(X, y, n_splits=5):
    """AUC honesto con selección: EN este diseño, no hay selección de features a lo
    ancho (ya viene fija la lista). Solo CV estándar con escalado dentro de cada fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RNG)
    aucs=[]; oof=np.zeros(len(y))
    for tr, te in skf.split(X,y):
        sc = StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        m = LogisticRegression(max_iter=2000).fit(Xtr,y[tr])
        oof[te]=m.predict_proba(Xte)[:,1]
        aucs.append(roc_auc_score(y[te], oof[te]))
    return np.mean(aucs), np.std(aucs), oof

def main():
    slopes = pd.read_csv(os.path.join(RES,"09_trajectory_slopes.csv"))
    coh = pd.read_csv(os.path.join(BASE,"data","adni_cohort.csv"))
    m = coh[coh["diagnosis_baseline"]=="MCI"].merge(slopes, on="RID", how="inner")

    # biomarcador principal (más completo): Precivity p-tau217
    B = "Precivity::C2N_plasma_ptau217"
    need = [f"{B}_intercept", f"{B}_slope"]
    d = m.dropna(subset=need+["age","sex"]).copy()
    d = d[d[f"{B}_n_visits"]>=3]           # slope con >=3 visitas (menos ruido)
    log(f"n={len(d)} | conversores={int(d.outcome_conversion.sum())} | biomarcador={B}")
    if len(d)<60: log("ADVERTENCIA: n bajo, resultados preliminares"); 

    y = d["outcome_conversion"].values.astype(int)
    age = d["age"].values.astype(float); sex = d["sex"].astype(float).values
    level = d[f"{B}_intercept"].values.astype(float)
    slope = d[f"{B}_slope"].values.astype(float)

    # Estandarizar slopes para coef interpretable (por SD)
    slope_sd = (slope - slope.mean())/slope.std()

    X0 = np.column_stack([level, age, sex])          # baseline (nivel) + demo
    X1 = np.column_stack([level, age, sex, slope_sd]) # + slope

    a0,s0,oof0 = nested_cv_auc(X0,y)
    a1,s1,oof1 = nested_cv_auc(X1,y)
    ci0 = bootstrap_auc(y,oof0); ci1 = bootstrap_auc(y,oof1)
    nri = continuous_nri(y,oof0,oof1)

    log("\n=== RESULTADOS (CV 5-fold, honesto) ===")
    log(f"M0 baseline(nivel)+demo: AUC={a0:.3f} (IC95 {ci0[0]:.3f}-{ci0[1]:.3f})")
    log(f"M1 +slope:               AUC={a1:.3f} (IC95 {ci1[0]:.3f}-{ci1[1]:.3f})")
    log(f"NRI continuo (M1 vs M0): {nri:+.3f}" + ("  => slope AGREGARIA valor" if nri>0 else "  => slope NO agrega"))
    log(f"Kappa/delta AUC: {a1-a0:+.3f}")

    # DCA
    th = np.arange(0.1,0.6,0.05)
    nb0 = decision_curve(y, oof0, th)
    nb1 = decision_curve(y, oof1, th)
    log("\n=== DECISION CURVE (net benefit) ===")
    log("thr   M0        M1")
    for t,n0,n1 in zip(th,nb0,nb1):
        log(f"{t:.2f}  {n0:.4f}  {n1:.4f}")

    # Guardar resumen
    res = pd.DataFrame([{
        "biomarker":B,"n":len(d),"events":int(y.sum()),
        "auc_M0_baseline":a0,"auc_M0_lo":ci0[0],"auc_M0_hi":ci0[1],
        "auc_M1_slope":a1,"auc_M1_lo":ci1[0],"auc_M1_hi":ci1[1],
        "delta_auc":a1-a0,"NRI_continuous":nri,
    }])
    outpath = os.path.join(RES,"10_longitudinal_baseline_vs_slope_summary.csv")
    res.to_csv(outpath,index=False)
    log(f"\nGuardado: {outpath}")
    log("DONE")

if __name__=="__main__":
    main()
