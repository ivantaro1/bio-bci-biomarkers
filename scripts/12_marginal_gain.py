#!/usr/bin/env python3
"""
bio_bci — Script 12: Ganancia MARGINAL de compartimentos en n común (Tabla B).

Objetivo: responder la pregunta head-to-head que la Tabla A no puede: en los MISMOS
sujetos (n común), ¿cuánto AUC/NRI/DCA gana añadir cada compartimento?

Modelos anidados (de menor a mayor invasividad), todos en el MISMO n=~159:
  M1 = demografía (edad, sexo, educación)
  M2 = M1 + plasma clásico (p-tau217, NfL, GFAP)
  M3 = M2 + CSF clásico (Aβ42, t-tau, p-tau181)

Métricas por modelo: AUC + IC95 bootstrap, y entre modelos adyacentes:
  - NRI continuo (M2 vs M1, M3 vs M2)
  - DCA (decision curve) para ver decisión clínica en umbrales relevantes

MARCO HONESTO (lección script 07):
  - CV 5-fold + IC95 bootstrap SIEMPRE.
  - Estandarización y fit DENTRO de cada fold (sin fuga).
  - n común listwise: cada modelo usa exactamente los mismos sujetos que el M3.
  - NA no imputados: se exige presencia de TODOS los features de M3.

Salida: results/12_marginal_gain_commonN.csv + .log (+ opcional figuras).
Se ejecuta con el venv bci_env. Solo resúmenes al chat (regla del proyecto).
"""
import os, sys, logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

BASE = "/home/ivan/papers/bio_bci"
DATA = os.path.join(BASE, "data")
RES  = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)
RNG = 42

logging.basicConfig(filename=os.path.join(RES,"12_marginal_gain_commonN.log"),
                    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
def log(m): logging.info(m); print(m)

def bootstrap_auc(y,p,n_boot=1000):
    rng=np.random.default_rng(RNG); idx=np.arange(len(y)); a=[]
    for _ in range(n_boot):
        b=rng.choice(idx,size=len(y),replace=True); a.append(roc_auc_score(y[b],p[b]))
    return np.percentile(a,[2.5,97.5])

def cv_oof(X,y,n_splits=5):
    skf=StratifiedKFold(n_splits,shuffle=True,random_state=RNG)
    oof=np.zeros(len(y))
    for tr,te in skf.split(X,y):
        sc=RobustScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        m=LogisticRegression(max_iter=3000,class_weight="balanced").fit(Xtr,y[tr])
        oof[te]=m.predict_proba(Xte)[:,1]
    return oof

def continuous_nri(y,p_old,p_new):
    ev=y==1; nev=y==0
    up_ev=np.mean(p_new[ev]>p_old[ev]); dn_ev=np.mean(p_new[ev]<p_old[ev])
    up_nev=np.mean(p_new[nev]>p_old[nev]); dn_nev=np.mean(p_new[nev]<p_old[nev])
    return (up_ev-dn_ev)-(up_nev-dn_nev)

def net_benefit(y,p,th):
    pred=(p>=th).astype(int); n=len(y)
    tp=np.sum((pred==1)&(y==1)); fp=np.sum((pred==1)&(y==0))
    return (tp/n)-(fp/n)*(th/(1-th))

def main():
    coh=pd.read_csv(os.path.join(DATA,"adni_cohort.csv"))
    num_cols=["age","sex","education","plasma_ptau217","plasma_nfl","plasma_gfap",
              "csf_abeta","csf_ttau","csf_ptau"]
    d=coh[coh["diagnosis_baseline"]=="MCI"].copy()
    for c in num_cols: d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna(subset=num_cols+["outcome_conversion"])   # n común listwise (igual que M3)
    y=d["outcome_conversion"].astype(int).values
    log(f"n común = {len(d)} | eventos = {int(y.sum())}")

    featsets={
      "M1_demo":    ["age","sex","education"],
      "M2_+plasma": ["age","sex","education","plasma_ptau217","plasma_nfl","plasma_gfap"],
      "M3_+CSF":    ["age","sex","education","plasma_ptau217","plasma_nfl","plasma_gfap",
                     "csf_abeta","csf_ttau","csf_ptau"],
    }
    oof={}
    for name,feats in featsets.items():
        X=d[feats].values.astype(float)
        oof[name]=cv_oof(X,y)
        auc=roc_auc_score(y,oof[name]); lo,hi=bootstrap_auc(y,oof[name])
        log(f"{name}: AUC={auc:.3f} ({lo:.3f}-{hi:.3f})")

    a_m1=roc_auc_score(y,oof["M1_demo"]); a_m2=roc_auc_score(y,oof["M2_+plasma"]); a_m3=roc_auc_score(y,oof["M3_+CSF"])
    nri_p = continuous_nri(y,oof["M1_demo"],oof["M2_+plasma"])
    nri_c = continuous_nri(y,oof["M2_+plasma"],oof["M3_+CSF"])

    log("\n=== GANANCIA MARGINAL (en n común) ===")
    log(f"Añadir plasma a demo    : deltaAUC={a_m2-a_m1:+.3f} | NRI={nri_p:+.3f}")
    log(f"Añadir CSF a demo+plasma: deltaAUC={a_m3-a_m2:+.3f} | NRI={nri_c:+.3f}")

    # DCA en umbrales clínicos (~0.3-0.5, prevalencia de conversión en cohorte)
    prev=float(y.mean())
    log(f"\nPrevalencia (riesgo base): {prev:.3f}")
    log("=== DECISION CURVE (net benefit) ===")
    ths=np.arange(0.20,0.51,0.05)
    log("thr   M1_demo  M2_+plasma  M3_+CSF")
    rows=[]
    for t in ths:
        nb=[net_benefit(y,oof[k],t) for k in ["M1_demo","M2_+plasma","M3_+CSF"]]
        log(f"{t:.2f}   {nb[0]:.4f}    {nb[1]:.4f}    {nb[2]:.4f}")
        rows.append(dict(threshold=round(t,2),net_benefit_demo=nb[0],
                         net_benefit_plasma=nb[1],net_benefit_csf=nb[2]))

    res=pd.DataFrame([{
      "n":len(d),"eventos":int(y.sum()),
      "auc_demo":round(a_m1,3),"auc_plus_plasma":round(a_m2,3),"auc_plus_csf":round(a_m3,3),
      "delta_plasma_vs_demo":round(a_m2-a_m1,3),"delta_csf_vs_plasma":round(a_m3-a_m2,3),
      "NRI_plus_plasma":round(nri_p,3),"NRI_plus_csf":round(nri_c,3),
    }])
    res.to_csv(os.path.join(RES,"12_marginal_gain_commonN_summary.csv"),index=False)
    pd.DataFrame(rows).to_csv(os.path.join(RES,"12_marginal_gain_dca.csv"),index=False)
    log("\nGuardado: results/12_marginal_gain_commonN_summary.csv + 12_marginal_gain_dca.csv")
    log("DONE")

if __name__=="__main__":
    main()
