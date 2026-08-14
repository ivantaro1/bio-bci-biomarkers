"""
Script 05: Experimentos — barrido de modelos × conjuntos de features + SHAP
==========================================================================
Objetivo: encontrar qué combinación (conjunto de biomarcadores × algoritmo)
rinde más para predecir conversión MCI->AD, manteniendo CV honesta + IC95.

Conjuntos de features (1 fila = baseline, outcome = conversion futura):
  - csf            : CSF (abeta, ptau, ttau) + demografia                (n~636)
  - csf_ratios     : csf + ratio ptau/abeta + demografia
  - plasma         : plasma moderno (ptau217, nfl, gfap, abeta_ratio) + demo (n~183)
  - plasma_ratios  : plasma + ptau217/abeta_ratio + demo
  - plasma_ms      : plasma MS (abeta42/40 MS + ratio) + csf + demo      (n~455)
  - combinado      : csf + plasma moderno + demo (solo quienes tienen ambos) (n~160)

Modelos: Logistic, RandomForest, XGBoost.
Salida: results/experiments_comparison.csv + SHAP del mejor modelo.

Uso:
  python3 scripts/05_experiments.py [--shap on|off]
"""
import os, sys, argparse, logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

LOG = "results/05_experiments.log"
os.makedirs("results", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
def log(msg):
    print(msg); logging.info(msg)

DATA = "data/adni_cohort.csv"

def sex_code(df):
    def sx(v):
        if pd.isna(v): return np.nan
        if v in ("M","F"): return 0 if v=="M" else 1
        try: return 0 if int(v)==1 else 1
        except: return np.nan
    df["sex"] = df["sex"].apply(sx)
    return df

def make_sets(df):
    """Construye los conjuntos de features con sus ratios + requisito de dato."""
    mci = df[df["diagnosis_baseline"]=="MCI"].copy()
    sets = {}

    def wrap(feats, drop_key, outname):
        d = mci[["outcome_conversion","time_to_conversion_years","time_to_censor_years"]+feats].copy()
        d = d[d["outcome_conversion"].notna()].copy()
        before = len(d)
        d = d.dropna(subset=drop_key+["outcome_conversion"])
        if len(d) < before:
            log(f"      {outname}: exige {drop_key} -> {before}->{len(d)} sujetos")
        return {"data": d, "feats": [f for f in feats if f in d.columns]}

    DEMO = ["age","sex","education"]

    # CSF
    feats = ["csf_abeta","csf_ptau","csf_ttau"]+DEMO
    sets["csf"] = wrap(feats, ["csf_abeta"], "csf")
    # CSF + ratio ptau/abeta
    mci["csf_ptau_abeta"] = mci["csf_ptau"]/mci["csf_abeta"]
    feats = ["csf_abeta","csf_ptau","csf_ttau","csf_ptau_abeta"]+DEMO
    sets["csf_ratios"] = wrap(feats, ["csf_abeta"], "csf_ratios")

    # Plasma moderno
    feats = ["plasma_ptau217","plasma_nfl","plasma_gfap","plasma_abeta_ratio"]+DEMO
    sets["plasma"] = wrap(feats, ["plasma_ptau217"], "plasma")
    # Plasma + ratio ptau217/abeta_ratio
    mci["plasma_ptau_abeta"] = mci["plasma_ptau217"]/mci["plasma_abeta_ratio"]
    feats = ["plasma_ptau217","plasma_nfl","plasma_gfap","plasma_abeta_ratio",
             "plasma_ptau_abeta"]+DEMO
    sets["plasma_ratios"] = wrap(feats, ["plasma_ptau217"], "plasma_ratios")

    # Plasma MS (cubre a 455) + csf
    mci["plasma_abeta_ratio_ms"] = mci["plasma_abeta42_ms"]/mci["plasma_abeta40_ms"]
    feats = ["plasma_abeta42_ms","plasma_abeta40_ms","plasma_abeta_ratio_ms",
             "csf_abeta","csf_ptau"]+DEMO
    sets["plasma_ms"] = wrap(feats, ["plasma_abeta42_ms"], "plasma_ms")

    # Combinado csf + plasma moderno (pocos, ambos presentes)
    feats = ["csf_abeta","csf_ptau","csf_ttau","plasma_ptau217","plasma_nfl",
             "plasma_gfap","plasma_abeta_ratio"]+DEMO
    sets["combinado"] = wrap(feats, ["csf_abeta","plasma_ptau217"], "combinado")

    return sets

def make_model(name):
    if name == "logistic":
        est = LogisticRegression(max_iter=3000, class_weight="balanced")
    elif name == "rf":
        est = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                     random_state=42, min_samples_leaf=3, n_jobs=-1)
    else:
        est = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3,
                            scale_pos_weight=None, eval_metric="logloss",
                            random_state=42, use_label_encoder=False)
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", est)])

def bootstrap_auc(y, p, n_boot=1500, seed=7):
    rng = np.random.default_rng(seed); n=len(y); out=[]
    y = np.asarray(y); p = np.asarray(p)
    for _ in range(n_boot):
        idx = rng.integers(0,n,n)
        if len(np.unique(y[idx]))<2: continue
        out.append(roc_auc_score(y[idx], p[idx]))
    a = np.array(out)
    return float(np.percentile(a,2.5)), float(np.percentile(a,97.5))

def run_experiments(sets, models):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows=[]
    best = None
    for sname, spec in sets.items():
        d, feats = spec["data"], spec["feats"]
        d = sex_code(d.copy())
        feats = [f for f in feats if f in d.columns]
        X = d[feats]; y = d["outcome_conversion"].astype(int).values
        n, ev = len(y), y.sum()
        log(f"\n=== Conjunto {sname}: n={n}, eventos={ev}, feats={feats}")
        for mname in models:
            model = make_model(mname)
            p = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:,1]
            auc = roc_auc_score(y,p)
            lo,hi = bootstrap_auc(y,p)
            log(f"    {mname:8s}: AUC={auc:.3f} (IC95 {lo:.3f}-{hi:.3f})")
            rows.append(dict(conjunto=sname, modelo=mname, n=n, eventos=ev,
                             auc=round(auc,3), auc_lo=round(lo,3), auc_hi=round(hi,3),
                             n_features=len(feats)))
            if best is None or auc>best[0]:
                best = (auc, sname, mname, model, X, y, feats)
    return pd.DataFrame(rows), best

def shap_analysis(X, y, feats, model, outname):
    """SHAP global (TreeExplainer si es RF/XGB) + figura."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    clf = model.named_steps["clf"]
    Xs = model.named_steps["scale"].transform(model.named_steps["impute"].transform(X))
    Xdf = pd.DataFrame(Xs, columns=feats)
    if hasattr(clf, "predict") and ("XGB" in type(clf).__name__ or "Forest" in type(clf).__name__):
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(Xdf)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        # beeswarm
        plt.figure(figsize=(8,6))
        shap.summary_plot(shap_values, Xdf, show=False, max_display=12)
        p1 = f"results/figures/shap_{outname}.png"
        plt.tight_layout(); plt.savefig(p1, dpi=150); plt.close()
        log(f"  SHAP beeswarm -> {p1}")
        # importancia global
        imp = pd.Series(np.abs(shap_values).mean(0), index=feats).sort_values(ascending=False)
        p2 = f"results/figures/shap_{outname}_importance.png"
        plt.figure(figsize=(6,6)); imp.plot(kind="barh")
        plt.title("SHAP mean |value| (importancia global)")
        plt.tight_layout(); plt.savefig(p2, dpi=150); plt.close()
        log(f"  SHAP importancia -> {p2}")
        log("  Top features SHAP:")
        for k,v in imp.head(10).items():
            log(f"    {k}: {v:.4f}")
        imp.to_csv(f"results/shap_{outname}_importance.csv")
    else:
        # shap linear para logistic
        explainer = shap.LinearExplainer(clf, Xdf)
        shap_values = explainer.shap_values(Xdf)
        plt.figure(figsize=(8,6))
        shap.summary_plot(shap_values, Xdf, show=False, max_display=12)
        p = f"results/figures/shap_{outname}.png"
        plt.tight_layout(); plt.savefig(p, dpi=150); plt.close()
        log(f"  SHAP (linear) -> {p}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shap", default="on", choices=["on","off"])
    args = ap.parse_args()
    log("="*60); log("INICIO 05 experimentos"); log("="*60)
    df = pd.read_csv(DATA, dtype={"RID":str})
    sets = make_sets(df)
    models = ["logistic","rf","xgb"]
    comp, best = run_experiments(sets, models)
    outp = "results/experiments_comparison.csv"
    comp.to_csv(outp, index=False)
    log(f"\nCOMPARATIVA guardada: {outp}")
    # tabla ordenada por AUC
    log("\n=== TOP 5 (AUC desc) ===")
    top = comp.sort_values("auc", ascending=False).head(5)
    for _,r in top.iterrows():
        log(f"  {r['conjunto']:14s} {r['modelo']:8s} AUC={r['auc']} ({r['auc_lo']}-{r['auc_hi']}) n={r['n']}")

    # SHAP del mejor modelo si se pide
    if args.shap=="on" and best is not None:
        auc,sname,mname,model,X,y,feats = best
        log(f"\nSHAP del mejor: conjunto={sname} modelo={mname} AUC={auc:.3f}")
        model.fit(X, y)  # fit al dataset completo para SHAP
        shap_analysis(X, y, feats, model, f"{sname}_{mname}")

if __name__ == "__main__":
    main()
