#!/usr/bin/env python3
"""
bio_bci — Script 14: APOE4 → conversión MCI→AD (Cox + ajuste).

Cierra la vía APOE con la metodología HONESTA que el n permite:
  - (a) APOE4 SOLO predice conversión?   → Cox (n=295): HR por dosis de e4, con
        tiempo al evento (t_conv si conversor, t_censor si censurado).
  - (b) AJUSTAR por APOE4 cambia los biomarcadores? → comparar el modelo de
        biomarcadores (CSF/plasma) CON y SIN apoe4 como covariable, en los sujetos
        que tienen ambos (n pequeño, se reporta como descriptivo).

NO se hace interacción APOE×biomarcador porque el cruce n=33 con ~7 eventos no tiene
potencia (sería sobreinterpretación).

Salidas: results/14_apoe_cox_summary.csv + .log.
Venv bci_env. Solo resúmenes al chat (regla del proyecto).
"""
import os, sys, logging
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BASE="/home/ivan/papers/bio_bci"
DATA=os.path.join(BASE,"data"); RES=os.path.join(BASE,"results")
RNG=42
logging.basicConfig(filename=os.path.join(RES,"14_apoe_cox.log"),
                    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
def log(m): logging.info(m); print(m)

def bootstrap_auc(y,p,n_boot=1000):
    rng=np.random.default_rng(RNG); idx=np.arange(len(y)); a=[]
    for _ in range(n_boot):
        b=rng.choice(idx,size=len(y),replace=True); a.append(roc_auc_score(y[b],p[b]))
    return np.percentile(a,[2.5,97.5])

def main():
    coh=pd.read_csv(os.path.join(DATA,"adni_cohort.csv"))
    for c in ["age","sex","apoe4","plasma_ptau217","plasma_nfl","plasma_gfap",
              "csf_abeta","csf_ttau","csf_ptau","education"]:
        coh[c]=pd.to_numeric(coh[c],errors="coerce")
    mci=coh[coh["diagnosis_baseline"]=="MCI"].drop_duplicates("RID").copy()
    mci["t_event"]=np.where(mci["outcome_conversion"]==1,
                            mci["time_to_conversion_years"], mci["time_to_censor_years"])
    mci=mci.dropna(subset=["t_event","outcome_conversion"])

    # ---------- (a) Cox APOE4 -> conversión ----------
    sub=mci.dropna(subset=["apoe4"]).copy()
    log(f"(a) Cox APOE4→conversión: n={len(sub)}, eventos={int(sub.outcome_conversion.sum())}")
    cph=CoxPHFitter()
    df=sub[["t_event","outcome_conversion","apoe4","age","sex"]].dropna()
    cph.fit(df, duration_col="t_event", event_col="outcome_conversion")
    hr = cph.params_["apoe4"]
    ci = cph.confidence_intervals_.loc["apoe4"].values  # DataFrame indexado por covariable
    lo, hi = ci[0], ci[1]
    pv = float(cph.summary["p"]["apoe4"])
    log(f"  apoe4 (por alelo e4, ajustado edad+sexo): HR={np.exp(hr):.3f} "
        f"({np.exp(lo):.3f}-{np.exp(hi):.3f}) p={pv:.3g}")

    # Kaplan-Meier-lish: no log-rank, solo reportar tasa cruda por dosis
    tab=sub.groupby("apoe4")["outcome_conversion"].agg(["size","sum","mean"])
    tab["tasa"]=(tab["sum"]/tab["size"]*100).round(1)
    log("  tasa conversión por dosis e4:")
    log(tab[["size","tasa"]].to_string())

    # ---------- (b) Ajuste por APOE4 en modelos de biomarcadores ----------
    # En el subconjunto con apoe4+CSF y apoe4+plasma (n chico, descriptivo)
    featsets={"CSF":["csf_abeta","csf_ttau","csf_ptau"],
              "plasma":["plasma_ptau217","plasma_nfl","plasma_gfap"]}
    log("\n(b) Modelos biomarcador ± apoe4 (descriptivo, n chico):")
    b_rows=[]
    for name,feats in featsets.items():
        cc=sub.dropna(subset=feats+["age","sex"]).copy()
        if len(cc)<25: 
            log(f"  {name}: n={len(cc)} <25, skip"); continue
        y=cc["outcome_conversion"].astype(int).values
        Xb=cc[feats+["age","sex"]].values.astype(float)
        Xba=cc[feats+["age","sex","apoe4"]].values.astype(float)
        def cv(X):
            skf=StratifiedKFold(5,shuffle=True,random_state=RNG); oof=np.zeros(len(y))
            for tr,te in skf.split(X,y):
                sc=RobustScaler().fit(X[tr]); m=LogisticRegression(max_iter=3000,class_weight="balanced").fit(sc.transform(X[tr]),y[tr])
                oof[te]=m.predict_proba(sc.transform(X[te]))[:,1]
            return roc_auc_score(y,oof)
        a0=cv(Xb); a1=cv(Xba)
        log(f"  {name}: n={len(cc)} ev={int(y.sum())} | AUC sin apoe={a0:.3f} | con apoe={a1:.3f} | Δ={a1-a0:+.3f}")
        b_rows.append(dict(model=name,n=len(cc),eventos=int(y.sum()),
                           auc_sin_apoe=round(a0,3),auc_con_apoe=round(a1,3),
                           delta=round(a1-a0,3)))
    pd.DataFrame(b_rows).to_csv(os.path.join(RES,"14_apoe_adjust.csv"),index=False)
    pd.DataFrame([{"analisis":"cox_apoe4","n":len(sub),"eventos":int(sub.outcome_conversion.sum()),
                   "HR_apoe4":float(np.exp(hr)),"HR_lo":float(np.exp(lo)),"HR_hi":float(np.exp(hi)),
                   "p":float(pv)}]).to_csv(os.path.join(RES,"14_apoe_cox_summary.csv"),index=False)
    log("\nGuardado: results/14_apoe_cox_summary.csv + 14_apoe_adjust.csv")
    log("DONE")

if __name__=="__main__":
    main()
