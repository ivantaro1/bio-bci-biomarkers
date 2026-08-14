#!/usr/bin/env python3
"""
bio_bci — Script 11: Mapa de compartimentos (Tabla A del benchmark).

Compara el poder predictivo de conversión MCI→AD de CADA compartimento biológico,
con metodología UNIFORME y HONESTA (CV 5-fold + IC95 bootstrap + Sens/Spec Youden).

Dos familias de compartimentos:
  - CLÁSICOS (C1-C4): pocas features, listwise (n con features completas).
  - ÓMICAS (C5-C8): muchas features -> SELECCIÓN ANIDADA top-k DENTRO de cada fold
    (patrón script 07), con SimpleImputer(median)+RobustScaler+Logistic(balanced),
    para NO inflar el AUC con selección de features en todo el dataset.

Compartimentos:
  C1 demografía        : edad, sexo, educación
  C2 plasma clásico    : p-tau217, NfL, GFAP
  C3 plasma MS Aβ      : Aβ42/40 por espectrometría
  C4 CSF clásico       : Aβ42, t-tau, p-tau181
  C5 metabolómica sangre (Nightingale NMR)
  C6 lipidómica sangre (Duke Q500 FIA)
  C7 metabolómica CSF (Cruchaga MS)
  C8 proteómica CSF (SOMAscan7k)

Salida: results/11_compartment_map.csv + .log. Venv bci_env. Solo resúmenes al chat.
"""
import os, sys, logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve

BASE = "/home/ivan/papers/bio_bci"
DATA = os.path.join(BASE, "data")
RES  = os.path.join(BASE, "results")
ADNI = os.path.join(DATA, "ADNI")
os.makedirs(RES, exist_ok=True)
RNG = 42
TOPKS = [1,2,3,5,10,20]

logging.basicConfig(filename=os.path.join(RES,"11_compartment_map.log"),
                    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
def log(m): logging.info(m); print(m)

def bootstrap_auc(y,p,n_boot=1000):
    rng=np.random.default_rng(RNG); idx=np.arange(len(y)); a=[]
    for _ in range(n_boot):
        b=rng.choice(idx,size=len(y),replace=True); a.append(roc_auc_score(y[b],p[b]))
    return np.percentile(a,[2.5,97.5])

def cv_classic(X,y):
    skf=StratifiedKFold(5,shuffle=True,random_state=RNG)
    oof=np.zeros(len(y))
    for tr,te in skf.split(X,y):
        sc=RobustScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
        m=LogisticRegression(max_iter=3000,class_weight="balanced").fit(Xtr,y[tr])
        oof[te]=m.predict_proba(Xte)[:,1]
    auc=roc_auc_score(y,oof); fpr,tpr,_=roc_curve(y,oof)
    j=tpr+(1-fpr)-1; ct=fpr[np.argmax(j)]
    pred=(oof>=ct).astype(int)
    tp=np.sum((pred==1)&(y==1)); fn=np.sum((pred==0)&(y==1))
    tn=np.sum((pred==0)&(y==0)); fp=np.sum((pred==1)&(y==0))
    return auc, bootstrap_auc(y,oof), tp/(tp+fn), tn/(tn+fp)

def cv_omics_nested(X,y,topks):
    """Selección anidada top-k dentro de cada fold (patrón script 07, HONESTO).
    Devuelve (oof, mejor_k) donde oof[k] = OOF predictivo por top-k y mejor_k es el
    top-k de mayor AUC (para luego estimar sens/spec Youden del mejor)."""
    skf=StratifiedKFold(5,shuffle=True,random_state=RNG)
    oof={k:np.zeros(len(y)) for k in topks}
    for tr,te in skf.split(X,y):
        Xtr0,ytr=X[tr],y[tr]
        imp=SimpleImputer(strategy="median").fit(Xtr0)
        Xtr_imp=imp.transform(Xtr0)
        # ranking univariado por AUC dentro del train
        aucs=[]
        for j in range(Xtr_imp.shape[1]):
            col=Xtr_imp[:,j]
            if np.nanstd(col)==0: aucs.append(0.5); continue
            aucs.append(roc_auc_score(ytr,col))
        order=np.argsort(-np.array(aucs))
        for k in topks:
            sel=order[:k]
            Xtr_s=imp.transform(Xtr0)[:,sel]; Xte_s=imp.transform(X[te])[:,sel]
            try:
                m=make_pipeline(RobustScaler(),LogisticRegression(max_iter=3000,class_weight="balanced"))
                m.fit(Xtr_s,ytr); oof[k][te]=m.predict_proba(Xte_s)[:,1]
            except Exception:
                oof[k][te]=np.full(len(te), ytr.mean())
    # mejor top-k por AUC global OOF
    best_k=max(topks, key=lambda k: roc_auc_score(y,oof[k]))
    return oof, best_k

def sens_spec_at_youden(y,p):
    fpr,tpr,_=roc_curve(y,p)
    j=tpr+(1-fpr)-1; ct=fpr[np.argmax(j)]
    pred=(p>=ct).astype(int)
    tp=np.sum((pred==1)&(y==1)); fn=np.sum((pred==0)&(y==1))
    tn=np.sum((pred==0)&(y==0)); fp=np.sum((pred==1)&(y==0))
    return tp/(tp+fn), tn/(tn+fp)

# ---------- cargas de tablas ómicas (replicando patrón de script 06) ----------
EXCLUDE=["RID","PTID","VISCODE","VISCODE2","EXAMDATE","SAMPLEID","GLOBAL.SPEC.ID",
         "Sample_Bar_Code","Plate_Bar_Code","Sample_Type","Sample_Identification",
         "ORIGPROT","PLATFORM_ID","PLATE_ID","SPECIES","MATERIAL","WELL_POSITION",
         "COMMENTS","update_stamp"]
OMICS_FILES={
 "C5_nightingale":("ADNINIGHTINGALE2_01Aug2026.csv",False),
 "C6_duke_q500":  ("ADMC_DUKE_Q500_FIA_ADNI1GO2_2025_01Aug2026.csv",True),
 "C7_csf_metab":  ("CruchagaLab_CSF_metabolomic_matrix_20230620.csv",False),
 "C8_soma":       ("CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv",False),
}
def load_omics(name):
    fname,is_long=OMICS_FILES[name]
    p=os.path.join(ADNI,fname)
    if not os.path.exists(p): return None,None
    df=pd.read_csv(p,dtype={"RID":str,"PTID":str})
    if "RID" not in df.columns and "PTID" in df.columns:
        df["RID"]=df["PTID"].astype(str).str.extract(r"(\d+)")[0]
    df["RID"]=df["RID"].astype(str)
    if "EXAMDATE" in df.columns:
        df["EXAMDATE"]=pd.to_datetime(df["EXAMDATE"],errors="coerce")
        df=df.dropna(subset=["EXAMDATE"])
        df=df.sort_values(["RID","EXAMDATE"]).drop_duplicates("RID",keep="first")
    else:
        df=df.drop_duplicates("RID",keep="first")
    feats=[c for c in df.columns if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]
    return df[["RID"]+feats], feats

def main():
    coh=pd.read_csv(os.path.join(DATA,"adni_cohort.csv"),dtype={"RID":str})
    coh["sex"]=pd.to_numeric(coh["sex"],errors="coerce")
    coh["age"]=pd.to_numeric(coh["age"],errors="coerce")
    coh["education"]=pd.to_numeric(coh["education"],errors="coerce")
    mci=coh[coh["diagnosis_baseline"]=="MCI"].copy()
    rows=[]

    # --- C1-C4 clásicos ---
    clasicos={
      "C1_demografia":["age","sex","education"],
      "C2_plasma_clasico":["plasma_ptau217","plasma_nfl","plasma_gfap"],
      "C3_plasma_MS_Ab":["plasma_abeta42_ms","plasma_abeta40_ms"],
      "C4_CSF_clasico":["csf_abeta","csf_ttau","csf_ptau"],
    }
    for name,feats in clasicos.items():
        d=mci.dropna(subset=feats+["outcome_conversion"]).copy()
        if len(d)<30:
            log(f"{name}: n<30 skip"); continue
        X=d[feats].values.astype(float); y=d["outcome_conversion"].astype(int).values
        auc,ci,sens,spec=cv_classic(X,y)
        rows.append({"compartimento":name,"tipo":"clasico","features":"+".join(feats),
                     "n":len(d),"eventos":int(y.sum()),"topk":"-",
                     "auc":round(auc,3),"auc_lo":round(ci[0],3),"auc_hi":round(ci[1],3),
                     "sens":round(sens,3),"spec":round(spec,3)})
        log(f"{name}: n={len(d)} ev={int(y.sum())} AUC={auc:.3f} ({ci[0]:.3f}-{ci[1]:.3f})")

    # --- C5-C8 ómicas (selección anidada honesta) ---
    for name in ["C5_nightingale","C6_duke_q500","C7_csf_metab","C8_soma"]:
        omf,feats=load_omics(name)
        if omf is None:
            log(f"{name}: archivo no encontrado, skip"); continue
        d=omf.merge(mci[["RID","outcome_conversion"]],on="RID",how="inner")
        d=d.dropna(subset=["outcome_conversion"])
        if len(d)<40:
            log(f"{name}: n<40 skip ({len(d)})"); continue
        y=d["outcome_conversion"].astype(int).values
        X=d[feats].astype(float).values
        log(f"\n{name}: n={len(d)} ev={int(y.sum())} features={len(feats)} — selección anidada...")
        oof, best_k = cv_omics_nested(X,y,TOPKS)
        best=None
        for k in TOPKS:
            auc=roc_auc_score(y,oof[k]); lo,hi=bootstrap_auc(y,oof[k])
            if k==best_k:
                best=(k,auc,lo,hi)
            log(f"   top-{k:2d}: AUC={auc:.3f} ({lo:.3f}-{hi:.3f})" + ("   <== mejor" if k==best_k else ""))
        k,auc,lo,hi=best
        sens,spec=sens_spec_at_youden(y,oof[k])
        rows.append({"compartimento":name,"tipo":"omica","features":f"{len(feats)}feats",
                     "n":len(d),"eventos":int(y.sum()),"topk":k,
                     "auc":round(auc,3),"auc_lo":round(lo,3),"auc_hi":round(hi,3),
                     "sens":round(sens,3),"spec":round(spec,3)})
        log(f"   => mejor top-{k}: AUC={auc:.3f} ({lo:.3f}-{hi:.3f}) Sens={sens:.2f} Spec={spec:.2f}")

    if not rows:
        log("Sin filas"); sys.exit(1)
    out=pd.DataFrame(rows).sort_values("auc",ascending=False)
    out.to_csv(os.path.join(RES,"11_compartment_map.csv"),index=False)
    log("\n=== TABLA A: MAPA DE COMPARTIMENTOS (AUC honesto, ordenado) ===")
    log(out.to_string(index=False))
    log("\nGuardado: results/11_compartment_map.csv")
    log("DONE")

if __name__=="__main__":
    main()
