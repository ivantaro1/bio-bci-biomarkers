"""
CORRECCIÓN de fuga de datos — selección de features ANIDADA dentro de CV.
=======================================================================
Problema reportado por Iván: la selección top-k de proteínas SOMAscan se hacía
sobre el dataset COMPLETO (rf.fit(X,y) global) y luego se validaba con CV sobre
el subconjunto ya elegido → el AUC quedaba inflado (leakage).

FIX: calcular la importancia (y seleccionar top-k) DENTRO de cada fold del CV,
usando SOLO el train de cada fold. El test de cada fold evalúa un modelo cuyas
features se eligieron sin ver ese test.

Así obtenemos AUC honestos para:
  - top-1, top-2, top-5, top-10, top-20 proteínas SOMAscan
  - la lista de proteínas elegida es ESTABLE por fold? (reportar solape)
  - el umbral/gradiente con la mejor proteína (re-seleccionada dentro de CV)

Uso: python3 scripts/07_fix_leakage_soma.py [--topk 1,2,5,10,20]
"""
import os, sys, argparse, logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

LOG = "results/07_fix_leakage_soma.log"
os.makedirs("results", exist_ok=True)
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
def log(m): print(m); logging.info(m)

ADNI = "data/ADNI"
DATA = "data/adni_cohort.csv"
EX = ["RID","PTID","VISCODE","VISCODE2","EXAMDATE","SAMPLEID","update_stamp"]

def load():
    soma = pd.read_csv(f"{ADNI}/CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv",
                       dtype={"RID":str})
    soma["RID"] = soma["RID"].astype(str)
    soma = soma.drop_duplicates("RID", keep="first")
    feats = [c for c in soma.columns if c not in EX
             and pd.api.types.is_numeric_dtype(soma[c])]
    cohort = pd.read_csv(DATA, dtype={"RID":str})
    mci = cohort[(cohort["diagnosis_baseline"]=="MCI") & cohort["outcome_conversion"].notna()][["RID","outcome_conversion"]]
    d = soma[["RID"]+feats].merge(mci, on="RID", how="inner")
    X = d[feats].astype(float)
    y = d["outcome_conversion"].astype(int).values
    log(f"SOMAscan: {len(feats)} proteínas x {len(y)} MCI (eventos={y.sum()})")
    return X, y, feats

def bootstrap_auc(y, p, n_boot=1200, seed=7):
    rng = np.random.default_rng(seed); n=len(y); out=[]
    y=np.asarray(y); p=np.asarray(p)
    for _ in range(n_boot):
        i=rng.integers(0,n,n)
        if len(np.unique(y[i]))<2: continue
        out.append(roc_auc_score(y[i],p[i]))
    a=np.array(out); return float(np.percentile(a,2.5)), float(np.percentile(a,97.5))

def nested_cv_topk(X, y, feats, topks, n_splits=5, seed=42):
    """
    CV ANIDADA: en cada fold, selecciona top-k usando importancia RF SOLO sobre el
    train, entrena logistic sobre ese top-k y predice el test.
    Devuelve AUC por topk + la estabilidad de features seleccionadas entre folds.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X = pd.DataFrame(X, columns=feats)
    # acumular predicciones y selección por fold para cada topk
    oof = {k: np.zeros(len(y)) for k in topks}
    per_fold_selected = {k: [] for k in topks}
    fold_preds = []  # (y_test, p) por fold para bootstrap

    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y[tr], y[te]
        # 1) importancia SOLO con train (para seleccionar)
        imp_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("sc", RobustScaler()),
                             ("rf", RandomForestClassifier(n_estimators=300,
                                                           class_weight="balanced",
                                                           random_state=seed, n_jobs=-1,
                                                           min_samples_leaf=3))])
        imp_pipe.fit(Xtr, ytr)
        imp = pd.Series(imp_pipe.named_steps["rf"].feature_importances_, index=feats)
        ranking = imp.sort_values(ascending=False).index.tolist()
        # 2) para cada topk, entrenar + predecir test en el subconjunto
        for k in topks:
            sel = ranking[:k]
            per_fold_selected[k].append(set(sel))
            sub = Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("sc", RobustScaler()),
                            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])
            sub.fit(Xtr[sel], ytr)
            oof[k][te] = sub.predict_proba(Xte[sel])[:,1]
    return oof, per_fold_selected

def report_topk(oof, y, per_fold_selected, topks, feats):
    log("\n========== RESULTADOS CON SELECCIÓN ANIDADA (HONESTOS) ==========")
    rows = []
    for k in topks:
        p = oof[k]
        auc = roc_auc_score(y, p)
        lo, hi = bootstrap_auc(y, p)
        # estabilidad: cuántas features aparecen en TODOS los folds
        inter = set.intersection(*per_fold_selected[k])
        log(f"  top-{k:2d}: AUC={auc:.3f} (IC95 {lo:.3f}-{hi:.3f}) | "
            f"features comunes a todos los folds: {len(inter)}/{k}")
        rows.append(dict(k=k, auc=round(auc,3), lo=round(lo,3), hi=round(hi,3),
                         n=len(y), eventos=int(y.sum()),
                         estables_folds=len(inter)))
    pd.DataFrame(rows).to_csv("results/soma_nested_cv_topk.csv", index=False)
    log("\nGuardado: results/soma_nested_cv_topk.csv")
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", default="1,2,3,5,10,20")
    args = ap.parse_args()
    topks = [int(x) for x in args.topk.split(",")]
    log("="*60); log("FIX LEAKAGE — SOMAscan selección anidada en CV"); log("="*60)
    X, y, feats = load()
    oof, per_fold_sel = nested_cv_topk(X, y, feats, topks)
    report_topk(oof, y, per_fold_sel, topks, feats)

if __name__ == "__main__":
    main()
