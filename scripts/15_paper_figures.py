#!/usr/bin/env python3
"""
bio_bci — Script 15: Figuras del paper (genera 3 PNG con datos reales).

  Fig1  forest_compartment_auc.png  — Forest plot de la Tabla A (8 compartimentos, AUC+IC95)
  Fig2  dca_marginal_gain.png       — Decision-curve (net benefit) M1/M2/M3 + refs treat-all/none
  Fig3  roc_overlay_m1m2m3.png      — ROC overlay de M1 demografía / M2 +plasma / M3 +CSF (n=159)

Datos:
  - Forest: results/11_compartment_map.csv  (AUC e IC ya computados con fuga corregida)
  - DCA:    results/12_marginal_gain_dca.csv (CSV ya guardado por script 12)
  - ROC:    regenera OOF de M1/M2/M3 (misma lógica honesta CV5+scaler intra-fold,
            n común listwise) y guarda predictions para reuso.

Solo figuras + CSVs auxiliares. Resumen breve al chat.
Ejecutar: /home/ivan/tesis_bci/bci_env/bin/python scripts/15_paper_figures.py
"""
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve

BASE = "/home/ivan/papers/bio_bci"
DATA = os.path.join(BASE, "data")
RES  = os.path.join(BASE, "results")
FIG  = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
RNG = 42
PREV = 53/159  # prevalencia de eventos en n común (~0.333)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def cv_oof(X, y, n_splits=5):
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=RNG)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = RobustScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, y[tr])
        oof[te] = m.predict_proba(Xte)[:, 1]
    return oof


def fig1_forest():
    df = pd.read_csv(os.path.join(RES, "11_compartment_map.csv"))
    # etiquetas legibles para el paper, ordenadas de mejor a peor AUC
    labels = {
        "C2_plasma_clasico": "Plasma classic (p-tau217/NfL/GFAP)",
        "C8_soma": "CSF proteomics (SOMAscan 7k)",
        "C3_plasma_MS_Ab": "Plasma MS Aβ42/40",
        "C4_CSF_clasico": "CSF classic (Aβ42/tau)",
        "C7_csf_metab": "CSF metabolomics",
        "C6_duke_q500": "Plasma lipidomics (Duke)",
        "C1_demografia": "Demographics",
        "C5_nightingale": "Plasma metabolomics (Nightingale)",
    }
    d = df.sort_values("auc", ascending=False).copy()
    d["lab"] = d["compartimento"].map(labels)
    d["type"] = d["tipo"].map(lambda t: "Clinical" if t == "clasico" else "Omics")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = np.arange(len(d))[::-1]
    colors = ["#2c7fb8" if t == "Clinical" else "#d95f0e" for t in d["type"]]
    for yi, row, c in zip(y, d.itertuples(), colors):
        ax.plot([row.auc_lo, row.auc_hi], [yi, yi], color=c, lw=2.2, alpha=0.85)
        ax.plot(row.auc, yi, marker="s", ms=8, color=c)
        ax.text(row.auc_hi + 0.015, yi, f"{row.auc:.3f}  (n={int(row.n)})",
                va="center", ha="left", fontsize=8.5, color=c)
    ax.axvline(0.5, color="grey", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(d["lab"])
    ax.set_xlim(0.30, 1.0)
    ax.set_xlabel("AUC (95% CI) — leakage-controlled OOF")
    ax.set_title("Single-compartment benchmark: MCI to AD conversion")
    handles = [Line2D([0],[0], marker="s", ls="", color="#2c7fb8", label="Clinical compartment"),
               Line2D([0],[0], marker="s", ls="", color="#d95f0e", label="Omics compartment")]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG, "forest_compartment_auc.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"[Fig1] {out}")


def fig2_dca():
    df = pd.read_csv(os.path.join(RES, "12_marginal_gain_dca.csv"))
    th = df["threshold"].values
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(th, df["net_benefit_plasma"], marker="o", color="#2c7fb8", label="M2: demographics + plasma")
    ax.plot(th, df["net_benefit_csf"],  marker="s", color="#ae017e", label="M3: + CSF classic")
    ax.plot(th, df["net_benefit_demo"], marker="^", color="#636363", ls="--", label="M1: demographics")
    # líneas de referencia clínica
    treat_all = PREV - (1 - PREV) * th / (1 - th)
    ax.plot(th, np.maximum(treat_all, 0), color="grey", ls=":", lw=1, label="Treat all")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Risk threshold"); ax.set_ylabel("Net benefit")
    ax.set_title("Decision-curve analysis, n=159 (53 events)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    out = os.path.join(FIG, "dca_marginal_gain.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"[Fig2] {out}")


def fig3_roc():
    coh = pd.read_csv(os.path.join(DATA, "adni_cohort.csv"))
    num_cols = ["age", "sex", "education", "plasma_ptau217", "plasma_nfl", "plasma_gfap",
                "csf_abeta", "csf_ttau", "csf_ptau"]
    d = coh[coh["diagnosis_baseline"] == "MCI"].copy()
    for c in num_cols: d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=num_cols + ["outcome_conversion"])
    y = d["outcome_conversion"].astype(int).values
    n = len(d); ev = int(y.sum())
    print(f"[Fig3] n común = {n}, eventos = {ev}")

    featsets = {
        "M1: demographics":           ["age", "sex", "education"],
        "M2: + plasma classic":       ["age", "sex", "education", "plasma_ptau217", "plasma_nfl", "plasma_gfap"],
        "M3: + CSF classic":          ["age", "sex", "education", "plasma_ptau217", "plasma_nfl", "plasma_gfap",
                                      "csf_abeta", "csf_ttau", "csf_ptau"],
    }
    oof = {k: cv_oof(d[f].values.astype(float), y) for k, f in featsets.items()}
    # guardar predicciones para reuso
    pd.DataFrame({"y": y, **{k.replace(":", "").replace(" ", "_"): v for k, v in oof.items()}})\
      .to_csv(os.path.join(RES, "15_oof_predictions.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    colors = {"M1: demographics": "#636363", "M2: + plasma classic": "#2c7fb8",
              "M3: + CSF classic": "#ae017e"}
    for k, p in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, lw=2, color=colors[k], label=f"{k}  (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("MCI to AD conversion — OOF ROC (n=%d, %d events)" % (n, ev))
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = os.path.join(FIG, "roc_overlay_m1m2m3.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"[Fig3] {out}")


if __name__ == "__main__":
    fig1_forest()
    fig2_dca()
    fig3_roc()
    print("DONE")
