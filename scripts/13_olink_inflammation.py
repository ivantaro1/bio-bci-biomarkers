#!/usr/bin/env python3
"""
bio_bci — Script 13: Exploración OLINK inflamación (preliminar).

Explora si el panel Olink de inflamación (5,416 proteínas) tiene señal predictiva de
conversión MCI→AD. n es pequeño (=59 MCI, ~39 eventos) → análisis PRELIMINAR.

Metodología: selección anidada top-k dentro de cada fold (patrón script 07/11,
HONESTO — sin fuga de selección de features). Reporta AUC + IC95 bootstrap y las
proteínas top que emergen para interpretación biológica.

ADVERTENCIA DE HONESTIDAD: n=59 es insuficiente para afirmar nada sólido. El objetivo
es SOLAMENTE sondear si la vía inflamatoria merece más atención (y con qué tamaño de
muestra haría falta), no generar un número publicable.

Salidas: results/13_olink_inflammation.csv + .log + results/13_olink_top_proteins.csv
Se ejecuta con venv bci_env. Solo resúmenes al chat (regla del proyecto).
"""
import os, sys, logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

BASE = "/home/ivan/papers/bio_bci"
DATA = os.path.join(BASE, "data")
RES  = os.path.join(BASE, "results")
RNG = 42
TOPKS = [1,2,3,5,10,20,50]

logging.basicConfig(filename=os.path.join(RES,"13_olink_inflammation.log"),
                    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
def log(m): logging.info(m); print(m)

def bootstrap_auc(y,p,n_boot=1000):
    rng=np.random.default_rng(RNG); idx=np.arange(len(y)); a=[]
    for _ in range(n_boot):
        b=rng.choice(idx,size=len(y),replace=True); a.append(roc_auc_score(y[b],p[b]))
    return np.percentile(a,[2.5,97.5])

def main():
    path=os.path.join(DATA,"ADNI","ADNI_HMRI_Inflammation_Proteomics_Olink_NPX_20260512.csv")
    o=pd.read_csv(path,dtype={"RID":str}); o["RID"]=o["RID"].astype(str)
    prot=[c for c in o.columns if c not in ["PHASE","PTID","RID","EXAMDATE","VISCODE","VISCODE2","USERDATE"]]
    o=o.drop_duplicates("RID")
    log(f"Olink: {len(o)} RIDs únicos, {len(prot)} proteínas")

    coh=pd.read_csv(os.path.join(DATA,"adni_cohort.csv"),dtype={"RID":str})
    mci=coh[coh["diagnosis_baseline"]=="MCI"][["RID","outcome_conversion"]].drop_duplicates("RID")
    d=o.merge(mci,on="RID",how="inner").dropna(subset=["outcome_conversion"])
    if len(d)<30:
        log(f"n={len(d)} insuficiente"); sys.exit(1)
    y=d["outcome_conversion"].astype(int).values
    log(f"n={len(d)} | eventos={int(y.sum())} | prevalencia={y.mean():.2f}")

    X=d[prot].astype(float).values

    # Selección anidada dentro de cada fold
    skf=StratifiedKFold(5,shuffle=True,random_state=RNG)
    oof={k:np.zeros(len(y)) for k in TOPKS}
    sel_counts={k:{} for k in TOPKS}  # para ver qué proteínas elige cada fold
    for tr,te in skf.split(X,y):
        Xtr0,ytr=X[tr],y[tr]
        imp=SimpleImputer(strategy="median").fit(Xtr0)
        Xtr_imp=imp.transform(Xtr0)
        aucs=[]
        for j in range(Xtr_imp.shape[1]):
            col=Xtr_imp[:,j]
            if np.nanstd(col)==0: aucs.append(0.5); continue
            aucs.append(roc_auc_score(ytr,col))
        order=np.argsort(-np.array(aucs))
        for k in TOPKS:
            sel=order[:k]
            for f in sel: sel_counts[k][prot[f]]=sel_counts[k].get(prot[f],0)+1
            Xtr_s=imp.transform(Xtr0)[:,sel]; Xte_s=imp.transform(X[te])[:,sel]
            try:
                m=make_pipeline(RobustScaler(),LogisticRegression(max_iter=3000,class_weight="balanced"))
                m.fit(Xtr_s,ytr); oof[k][te]=m.predict_proba(Xte_s)[:,1]
            except Exception:
                oof[k][te]=np.full(len(te), ytr.mean())

    log("\n=== AUC honesto por top-k (Olink inflamación, n=%d) ===" % len(y))
    rows=[]
    for k in TOPKS:
        auc=roc_auc_score(y,oof[k]); lo,hi=bootstrap_auc(y,oof[k])
        log(f"  top-{k:3d}: AUC={auc:.3f} ({lo:.3f}-{hi:.3f})")
        rows.append(dict(k=k,auc=round(auc,3),lo=round(lo,3),hi=round(hi,3),
                         n=len(y),eventos=int(y.sum())))
    pd.DataFrame(rows).to_csv(os.path.join(RES,"13_olink_inflammation.csv"),index=False)

    # Proteínas más elegidas en folds (estabilidad) para top-20
    top20_counts=sel_counts.get(20,{})
    stab=sorted(top20_counts.items(), key=lambda x:-x[1])
    log("\n=== Proteínas más seleccionadas en folds (top-20, cuantas veces en 5 folds) ===")
    st=pd.DataFrame(stab[:25],columns=["proteina","folds_aparece"])
    log(st.head(25).to_string(index=False))
    st.to_csv(os.path.join(RES,"13_olink_top_proteins.csv"),index=False)
    log("\nGuardado: results/13_olink_inflammation.csv + 13_olink_top_proteins.csv")
    log("DONE")

if __name__=="__main__":
    main()
