"""
Script 06: Experimentos con tablas OMICAS (Nightingale NMR por ahora)
====================================================================
Objetivo: la idea de Iván — probar 2 caminos con features ricas (ómicas):

  CAMINO A (PCA primero):
    1. Normalizar todas las features ómicas (escalas distintas: 0-240, 1e9, etc.)
    2. PCA sobre la matriz de features (estandarizada)
    3. Entrenar modelos (logistic/RF/XGB) sobre los componentes principales
    4. Ver si los PCs predicen conversión MCI->AD

  CAMINO B (entrenar -> interpretar -> reentrenar):
    1. Entrenar modelo completo con todas las features (reg. + RF)
    2. SHAP / importancia para identificar variables clave
    3. Reentrenar solo con las variables clave
    4. Comparar AUC vs. modelo completo

Entrada: data/adni_cohort.csv (outcome) + tabla ómica (baseline por RID)
Uso:
  python3 scripts/06_omics_experiments.py --omics nightingale --path A|B|both
Salida: results/omics_* (CSV + figuras).
"""
import os, sys, argparse, logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

LOG = "results/06_omics_experiments.log"
os.makedirs("results", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
def log(msg):
    print(msg); logging.info(msg)

DATA = "data/adni_cohort.csv"
ADNI = "data/ADNI"

OMICS = {
    # nombre -> (archivo, es_long, deteccion de columna RID)
    "nightingale": ("ADNINIGHTINGALE2_01Aug2026.csv", False),
    "duke_q500":   ("ADMC_DUKE_Q500_FIA_ADNI1GO2_2025_01Aug2026.csv", True),
    "lipid_ba":    ("ADMC_BA_POSTPROC_06_28_18_01Aug2026.csv", False),
    "csf_metab":   ("CruchagaLab_CSF_metabolomic_matrix_20230620.csv", False),
    "csf_soma":    ("CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv", False),
}
# columnas no-feature a excluir (no son metabolitos)
EXCLUDE = ["RID","PTID","VISCODE","VISCODE2","EXAMDATE","SAMPLEID","GLOBAL.SPEC.ID",
           "Sample_Bar_Code","Plate_Bar_Code","Sample_Type","Sample_Identification",
           "ORIGPROT","PLATFORM_ID","PLATE_ID","SPECIES","MATERIAL","WELL_POSITION",
           "COMMENTS","update_stamp"]

def load_omics(name):
    fname, is_long = OMICS[name]
    df = pd.read_csv(f"{ADNI}/{fname}", dtype={"RID":str,"PTID":str})
    # normalizar RID a string
    if "RID" not in df.columns:
        df["RID"] = df["PTID"].astype(str).str.extract(r"(\d+)")[0]
    df["RID"] = df["RID"].astype(str)
    # baseline: si hay EXAMDATE, seleccionar la primera visita por RID
    if "EXAMDATE" in df.columns:
        df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
        df = df.dropna(subset=["EXAMDATE"])
        df = df.sort_values(["RID","EXAMDATE"]).drop_duplicates("RID", keep="first")
    else:
        df = df.drop_duplicates("RID", keep="first")
    # features = columnas numericas no excluidas
    feats = [c for c in df.columns if c not in EXCLUDE
             and pd.api.types.is_numeric_dtype(df[c])]
    df = df[["RID"]+feats]
    return df, feats

def merge_cohort(omics_df, feats):
    cohort = pd.read_csv(DATA, dtype={"RID":str})
    m = cohort[cohort["diagnosis_baseline"]=="MCI"].copy()
    m = m[m["outcome_conversion"].notna()]
    # cruzar con omica
    d = omics_df.merge(m[["RID","outcome_conversion"]], on="RID", how="inner")
    y = d["outcome_conversion"].astype(int).values
    X = d[feats].astype(float)
    return X, y, d["RID"].values

def make_model(name):
    if name == "logistic":
        est = LogisticRegression(max_iter=3000, class_weight="balanced")
    elif name == "rf":
        est = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                     random_state=42, min_samples_leaf=3, n_jobs=-1)
    else:
        est = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3,
                            eval_metric="logloss", random_state=42)
    return est

def bootstrap_auc(y, p, n_boot=1200, seed=7):
    rng = np.random.default_rng(seed); n=len(y); out=[]
    y=np.asarray(y); p=np.asarray(p)
    for _ in range(n_boot):
        idx=rng.integers(0,n,n)
        if len(np.unique(y[idx]))<2: continue
        out.append(roc_auc_score(y[idx],p[idx]))
    a=np.array(out)
    return float(np.percentile(a,2.5)), float(np.percentile(a,97.5))

def cv_auc(X, y, model, n_splits=5):
    # robusto a outliers en omicas: imputer + robust scaler + modelo
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", RobustScaler()),
                     ("clf", model)])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    p = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:,1]
    return roc_auc_score(y,p), p

def path_A_PCA(X, y, feats, name, models=["logistic","rf","xgb"]):
    log("\n================ CAMINO A: PCA primero ================")
    # estandarizar (Robust para robustez a outliers)
    imp = SimpleImputer(strategy="median")
    Ximp = pd.DataFrame(imp.fit_transform(X), columns=feats)
    if Ximp.shape[1] > 2:
        scale = RobustScaler()
        Xs = scale.fit_transform(Ximp)
    else:
        Xs = Ximp.values
    # PCA
    n_comp = min(30, Xs.shape[1], Xs.shape[0]-1)
    pca = PCA(n_components=n_comp, random_state=42)
    Z = pca.fit_transform(Xs)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    n90 = int(np.searchsorted(cum, 0.90)+1)
    log(f"  {len(feats)} features -> {n_comp} PCs; varianza: PC1-3={evr[:3].round(3)}")
    log(f"  PCs para 90% varianza: {n90}")
    rows=[]
    # a) probar con n_comp que cubre 90% varianza
    Zn = Z[:, :min(n90, n_comp)]
    for mname in models:
        auc,p = cv_auc(Zn, y, make_model(mname))
        lo,hi = bootstrap_auc(y,p)
        log(f"    [{mname}] sobre PCs(90%var={n90}): AUC={auc:.3f} ({lo:.3f}-{hi:.3f})")
        rows.append(dict(camino="A_PCA", model=mname, feats=f"PCs90(n={n90})",
                         auc=round(auc,3), lo=round(lo,3), hi=round(hi,3),
                         n=len(y), events=int(y.sum())))
    return rows, pca, Z, n90

def path_B_train_shap_retrain(X, y, feats, name):
    log("\n================ CAMINO B: entrenar -> SHAP -> reentrenar ================")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    # 1) modelo completo con RF (bueno para SHAP tree)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe_full = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", RobustScaler()),
                          ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])
    auc_full, p_full = cv_auc(X, y, LogisticRegression(max_iter=3000, class_weight="balanced"))
    lo_f, hi_f = bootstrap_auc(y,p_full)
    log(f"  Modelo completo (logistic, {len(feats)} feats): AUC={auc_full:.3f} ({lo_f:.3f}-{hi_f:.3f})")
    rows=[dict(camino="B_full", model="logistic", feats=f"todas(n={len(feats)})",
               auc=round(auc_full,3), lo=round(lo_f,3), hi=round(hi_f,3),
               n=len(y), events=int(y.sum()))]

    # 2) importancias de RF (barato y robusto)
    rf = Pipeline([("impute", SimpleImputer(strategy="median")),
                   ("scale", RobustScaler()),
                   ("clf", RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                                  random_state=42, min_samples_leaf=3, n_jobs=-1))])
    rf.fit(X, y)
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=feats)
    imp = imp.sort_values(ascending=False)
    # seleccionar top-k variables (k=10, 20 o hasta cubrir >90% de importancia)
    top10 = imp.head(10).index.tolist()
    top20 = imp.head(20).index.tolist()
    log("\n  Top-10 features por importancia RF:")
    for k,v in imp.head(10).items():
        log(f"    {k}: {v:.4f}")

    # 3) reentrenar con top-10 y top-20
    for kname, kfeats in [("top10", top10), ("top20", top20)]:
        Xk = X[feats] if False else pd.DataFrame(X, columns=feats)[kfeats]
        auc_k, p_k = cv_auc(Xk, y, LogisticRegression(max_iter=3000, class_weight="balanced"))
        lo_k, hi_k = bootstrap_auc(y, p_k)
        log(f"  Reentrenar con {kname} ({len(kfeats)} feats): AUC={auc_k:.3f} ({lo_k:.3f}-{hi_k:.3f})")
        rows.append(dict(camino=f"B_retrain", model="logistic", feats=f"{kname}(n={len(kfeats)})",
                         auc=round(auc_k,3), lo=round(lo_k,3), hi=round(hi_k,3),
                         n=len(y), events=int(y.sum())))
        # guardar lista de features
        pd.DataFrame({"feature":kfeats}).to_csv(f"results/omics_{name}_{kname}_features.csv", index=False)

    # 4) SHAP del modelo completo (linear) para interpretabilidad
    try:
        lr = LogisticRegression(max_iter=3000, class_weight="balanced")
        pipe_lr = Pipeline([("impute", SimpleImputer(strategy="median")),
                            ("scale", RobustScaler()), ("clf", lr)])
        pipe_lr.fit(X, y)
        Xt = pipe_lr.named_steps["scale"].transform(pipe_lr.named_steps["impute"].transform(
            pd.DataFrame(X, columns=feats)))
        Xdf = pd.DataFrame(Xt, columns=feats)
        expl = shap.LinearExplainer(pipe_lr.named_steps["clf"], Xdf)
        sv = expl.shap_values(Xdf)
        plt.figure(figsize=(9,7))
        shap.summary_plot(sv, Xdf, show=False, max_display=15)
        pimg = f"results/figures/shap_omics_{name}_full.png"
        plt.tight_layout(); plt.savefig(pimg, dpi=150); plt.close()
        log(f"  SHAP -> {pimg}")
        imp_shap = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
        imp_shap.to_csv(f"results/omics_{name}_shap_importance.csv")
        log("  Top-10 SHAP:")
        for k,v in imp_shap.head(10).items():
            log(f"    {k}: {v:.4f}")
    except Exception as e:
        log(f"  (SHAP falló: {e})")

    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omics", default="nightingale", choices=list(OMICS.keys()))
    ap.add_argument("--path", default="both", choices=["A","B","both"])
    args = ap.parse_args()
    log("="*60); log(f"INICIO 06 ómica={args.omics} path={args.path}"); log("="*60)
    odf, feats = load_omics(args.omics)
    X, y, rids = merge_cohort(odf, feats)
    log(f"  {args.omics}: {len(feats)} features ómicas x {len(X)} MCI-conversión (eventos={y.sum()})")

    allrows=[]
    if args.path in ("A","both"):
        rowsA, pca, Z, n90 = path_A_PCA(X, y, feats, args.omics)
        # guardar loadings top por PC1/PC2 (interpretabilidad de los grupos)
        try:
            load = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)],
                                index=feats)
            load["abs_PC1"] = load["PC1"].abs()
            load["abs_PC2"] = load["PC2"].abs()
            load.sort_values("abs_PC1", ascending=False).head(15).to_csv(
                f"results/omics_{args.omics}_PC1_loadings.csv")
            log(f"  Loadings top PC1/PC2 guardados en results/omics_{args.omics}_PC1_loadings.csv")
        except Exception as e:
            log(f"  (loadings: {e})")
        allrows += rowsA
    if args.path in ("B","both"):
        rowsB = path_B_train_shap_retrain(X, y, feats, args.omics)
        allrows += rowsB

    if allrows:
        dfr = pd.DataFrame(allrows)
        outp = f"results/omics_{args.omics}_comparison.csv"
        dfr.to_csv(outp, index=False)
        log(f"\nCOMPARATIVA ómica guardada: {outp}")
        log("\n=== Resumen caminos ===")
        for _,r in dfr.sort_values("auc", ascending=False).iterrows():
            log(f"  {r['camino']:10s} {r['model']:8s} {r['feats']:18s} AUC={r['auc']} ({r['lo']}-{r['hi']}) n={r['n']}")

if __name__ == "__main__":
    main()
