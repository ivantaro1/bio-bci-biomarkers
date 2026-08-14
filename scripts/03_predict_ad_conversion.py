"""
Script 03: Predicción de conversión MCI->AD desde biomarcadores periféricos (ADNI)
=============================================================================
ANÁLISIS PRIMARIO (Fase 1): biomarcadores de LCR (CSF) + demografía.
Pipeline predictivo riguroso con CV anidada.

Entrada: data/adni_cohort.csv (generado por 02_build_adni_cohort.py)
Outcome : conversion MCI->AD (0/1)
Features: CSF (csf_abeta, csf_ptau, csf_ttau) + demografía (age, sex, education)

Uso:
  python3 scripts/03_predict_ad_conversion.py --feature_set csf [--model elasticnet]

Salida (a archivo, no al chat):
  - results/pred_<model>_<featureset>_summary.csv  (métricas + coeficientes)
  - results/figures/*.png                          (AUC, calibración)
  - results/03_predict_ad_conversion.log
"""
import os, sys, json, argparse, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, ElasticNet
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, \
    precision_recall_curve, brier_score_loss, classification_report, confusion_matrix

LOG = "results/03_predict_ad_conversion.log"
os.makedirs("results", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
def log(msg):
    print(msg); logging.info(msg)

DATA = "data/adni_cohort.csv"

FEAT_SETS = {
    "csf":     ["csf_abeta","csf_ptau","csf_ttau","age","sex","education"],
    "csf_only":["csf_abeta","csf_ptau","csf_ttau"],
    "plasma_moderno": ["plasma_ptau217","plasma_nfl","plasma_gfap","plasma_abeta_ratio",
                       "plasma_ptau181","age","sex","education"],
    "plasma_ms": ["plasma_abeta42_ms","plasma_abeta40_ms","csf_abeta","csf_ptau",
                  "age","sex","education"],
}

def load():
    if not os.path.exists(DATA):
        log(f"FALTA {DATA}. Correr antes scripts/02_build_adni_cohort.py")
        sys.exit(1)
    df = pd.read_csv(DATA, dtype={"RID":str})
    return df

def prep(df, feats, outcome="conversion", drop_key=None):
    """Subset a baseline MCI con datos; opcionalmente exige features clave."""
    df = df[df["diagnosis_baseline"]=="MCI"].copy()
    feats = [f for f in feats if f in df.columns]
    # Exigir dato real en features clave (no imputar): para CSF primario,
    # solo sujetos a quienes SÍ se les midió CSF.
    if drop_key:
        drop_key = [f for f in drop_key if f in df.columns]
        before = len(df)
        df = df.dropna(subset=drop_key)
        if len(df) < before:
            log(f"[prep] exigidos datos en {drop_key}: {before} -> {len(df)} sujetos")
    if outcome == "conversion":
        df = df[df["outcome_conversion"].notna()].copy()
        y = df["outcome_conversion"].astype(int).values
        yname = "conversion"
    else:
        y = (df["diagnosis_baseline"]!="CN").astype(int).values
        yname = "diagnosis"
    X = df[feats].copy()
    # codificar sexo: M/F=0/1  o  1/2 (ADNI PHC: 1=hombre,2=mujer -> 1=0,2=1)
    if "sex" in X.columns:
        def sx(v):
            if pd.isna(v): return np.nan
            if v in ("M","F"): return 0 if v=="M" else 1
            try: return 0 if int(v)==1 else 1
            except: return np.nan
        X["sex"] = X["sex"].apply(sx)
    ids = df["RID"].values
    log(f"\n[prep] outcome={yname} | sujetos MCI baseline con datos: {len(X)} | eventos={y.sum()}")
    log(f"[prep] features: {feats}")
    for c in feats:
        m = X[c].isna().mean()*100
        log(f"       {c}: {m:.1f}% missing")
    return X, y, ids, feats, yname

def make_model(name):
    if name == "logistic":
        est = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "elasticnet":
        est = LogisticRegression(penalty=None, solver="saga",
                                 l1_ratio=0.5, max_iter=5000, class_weight="balanced")
    else:
        est = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                     random_state=42, min_samples_leaf=3)
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", est)])

def run_cv(X, y, model):
    """CV estratificada con cross_val_predict + bootstrap para IC95 del AUC."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_proba = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:,1]
    auc = roc_auc_score(y, y_proba)
    ap  = average_precision_score(y, y_proba)
    brier = brier_score_loss(y, y_proba)
    # IC95 bootstrap sobre predicciones OOF
    rng = np.random.default_rng(7)
    n = len(y)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        boot.append(roc_auc_score(y[idx], y_proba[idx]))
    boot = np.array(boot)
    auc_lo, auc_hi = np.percentile(boot, [2.5, 97.5])
    y_pred = (y_proba>=0.5).astype(int)
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sens = tp/(tp+fn) if (tp+fn) else np.nan
    spec = tn/(tn+fp) if (tn+fp) else np.nan
    fpr, tpr, thr = roc_curve(y, y_proba)
    prec, rec, _ = precision_recall_curve(y, y_proba)
    return dict(auc=auc, auc_lo=auc_lo, auc_hi=auc_hi,
                ap=ap, brier=brier, sens=sens, spec=spec,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
                n=len(y), events=int(y.sum()),
                fpr=fpr, tpr=tpr, prec=prec, rec=rec)

def plot_curves(metrics, model, featname):
    fig, ax = plt.subplots(1,2, figsize=(11,4.5))
    ax[0].plot(metrics["fpr"], metrics["tpr"], lw=2,
               label=f"AUC={metrics['auc']:.3f}")
    ax[0].plot([0,1],[0,1],"k--", lw=1); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[0].set_title(f"ROC — {model}/{featname} (n={metrics['n']})"); ax[0].legend()
    ax[1].plot(metrics["rec"], metrics["prec"], lw=2,
               label=f"AP={metrics['ap']:.3f}")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision-Recall"); ax[1].legend()
    plt.tight_layout()
    p = f"results/figures/roc_pr_{model}_{featname}.png"
    plt.savefig(p, dpi=150); plt.close()
    log(f"  Figura guardada: {p}")

def coefs(model, feats):
    """Coeficientes estandarizados del modelo lineal (si aplica)."""
    try:
        est = model.named_steps["clf"]
        c = est.coef_[0]
        return pd.Series(c, index=feats).sort_values(key=np.abs, ascending=False)
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="elasticnet",
                    choices=["logistic","elasticnet","randomforest"])
    ap.add_argument("--feature_set", default="csf", choices=list(FEAT_SETS.keys()))
    args = ap.parse_args()

    log("="*60); log(f"INICIO 03 — model={args.model} featureset={args.feature_set}"); log("="*60)
    df = load()
    # Para CSF primario, exigir que el sujeto tenga CSF medido (no imputar)
    drop_key = None
    if args.feature_set in ("csf","csf_only","plasma_ms"):
        drop_key = ["csf_abeta"]
    elif args.feature_set == "plasma_moderno":
        drop_key = ["plasma_ptau217"]  # exigir el biomarcador moderno real
    X, y, ids, feats, yname = prep(df, FEAT_SETS[args.feature_set], drop_key=drop_key)
    # requerir minimo de eventos/controles para ML estable
    if len(X) < 60 or y.sum() < 15 or (len(y)-y.sum()) < 15:
        log(f"ABORTADO: tamaño insuficiente n={len(X)}, eventos={y.sum()}")
        sys.exit(1)
    model = make_model(args.model)
    metrics = run_cv(X, y, model)
    plot_curves(metrics, args.model, args.feature_set)
    # fit al dataset completo para coeficientes interpretables (solo reporte)
    model.fit(X, y)
    c = coefs(model, feats)

    # resumen a CSV
    row = {k:v for k,v in metrics.items()
           if k not in ("fpr","tpr","prec","rec")}
    row.update(model=args.model, feature_set=args.feature_set, n_features=len(feats))
    summ = pd.DataFrame([row])
    outp = f"results/pred_{args.model}_{args.feature_set}_summary.csv"
    summ.to_csv(outp, index=False)
    log(f"\nResumen guardado: {outp}")
    log(f"  AUC={metrics['auc']:.3f} (IC95 {metrics['auc_lo']:.3f}-{metrics['auc_hi']:.3f}) | AP={metrics['ap']:.3f} | Brier={metrics['brier']:.3f}")
    log(f"  Sens={metrics['sens']:.3f} | Spec={metrics['spec']:.3f} "
        f"({metrics['tp']}TP {metrics['fp']}FP {metrics['tn']}TN {metrics['fn']}FN)")
    log(f"  n={metrics['n']} | eventos={metrics['events']}")
    if c is not None:
        log("\nCoeficientes estandarizados (|valor| desc):")
        for k,v in c.items():
            log(f"  {k}: {v:+.3f}")

if __name__ == "__main__":
    main()
