"""
Script 08: RE-DERIVACIÓN ANIDADA del umbral de neurodegeneración YWHAG (32→45→54%).
==================================================================================
Pendiente metodológico (doble-dipping) detectado por Iván — el mismo tipo de corrección
que ya se hizo con la fuga de SOMAscan (script 07).

Problema original:
  - YWHAG (14-3-3 gamma, código SOMAscan X4179.57) se eligió como "la mejor proteína"
    rankeando su AUC univariado sobre el dataset COMPLETO (AUC 0.725).
  - Luego los tertiles de riesgo (bajo/medio/alto) y sus tasas de conversión
    (32% / 45% / 54%) se calcularon sobre ese MISMO dataset completo.
  => Doble uso del test como selección + evaluación: el gradiente queda inflado.

Corrección anidada (idéntica filosofía a script 07):
  Dentro de cada fold de CV, usando SOLO el train:
    1. (re)seleccionar la mejor proteína por AUC univariado (solo train)
    2. derivar los cutpoints de los tertiles (33.3/66.7 percentiles) solo train
    3. asignar tertiles a los sujetos del TEST con esos cutpoints
    4. medir la tasa de conversión por tertile en el TEST (out-of-fold)
  El gradiente final se agrega OOF (cada sujeto queda en test exactamente 1 vez).

Se reportan DOS variantes honestas:
  A) "Seleccionada en CV" — la proteína top-1 se re-elige dentro de cada fold
     (espeja el protocolo de descubrimiento real; incluye la inestabilidad de identidad).
  B) "YWHAG fija (hipótesis a priori)" — biomarcador fijado por biología (14-3-3 ya se
     asocia a neurodegeneración), NO rankeado; solo el cutpoint del tertile se anida.
     Esta es la cifra defendible si el paper reclama el gradiente *específicamente* de YWHAG.

Además: umbral Youden OOF (train→test) para sensibilidad/especificidad honesta.

Uso: python3 scripts/08_rederive_ywhag_threshold.py [--seed 42 --folds 5]
Salida: results/08_ywhag_threshold_nested.csv, results/08_ywhag_threshold.log
"""
import os, sys, argparse, logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

LOG = "results/08_ywhag_threshold.log"
os.makedirs("results", exist_ok=True)
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
def log(m): print(m); logging.info(m)

ADNI = "data/ADNI"
DATA = "data/adni_cohort.csv"
SOMA = f"{ADNI}/CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv"
EX = ["RID","PTID","VISCODE","VISCODE2","EXAMDATE","SAMPLEID","update_stamp"]
YWHAG_CODE = "X4179.57"   # 14-3-3 protein gamma (best individual AUC 0.725)

def load():
    soma = pd.read_csv(SOMA, dtype={"RID": str})
    soma["RID"] = soma["RID"].astype(str)
    soma = soma.drop_duplicates("RID", keep="first")
    feats = [c for c in soma.columns if c not in EX
             and pd.api.types.is_numeric_dtype(soma[c])]
    cohort = pd.read_csv(DATA, dtype={"RID": str})
    mci = cohort[(cohort["diagnosis_baseline"] == "MCI")
                 & cohort["outcome_conversion"].notna()][["RID", "outcome_conversion"]]
    d = soma[["RID"] + feats].merge(mci, on="RID", how="inner")
    X = d[feats].astype(float)
    y = d["outcome_conversion"].astype(int).values
    log(f"SOMAscan: {len(feats)} proteínas x {len(y)} MCI (eventos={y.sum()})")
    if YWHAG_CODE not in feats:
        log(f"⚠️ ATENCIÓN: {YWHAG_CODE} NO está en la lista de features.")
    return X, y, feats


def univariate_auc(probe, y):
    """AUC univariado de una única columna (maneja NaN descartándolos)."""
    mask = ~np.isnan(probe)
    if mask.sum() < 2 or len(np.unique(y[mask])) < 2:
        return 0.5
    return roc_auc_score(y[mask], probe[mask])


def tertile_bins(values_train):
    """Cutpoints de tertiles (percentiles 33.3 y 66.7) sobre SOLO el train."""
    q = np.nanpercentile(values_train, [100/3, 200/3])
    return q[0], q[1]


def assign_tertile(v, lo, hi):
    if np.isnan(v):
        return -1
    if v < lo:
        return 0      # bajo
    if v < hi:
        return 1      # medio
    return 2          # alto


def nest_one(probe_train, y_train, probe_test, y_test):
    """Dado un biomarcador, deriva tertiles en train y evalúa gradiente en test.
    Devuelve listas paralelas (tertile, evento) OOF para este fold."""
    lo, hi = tertile_bins(probe_train)
    t_test = [assign_tertile(v, lo, hi) for v in probe_test]
    return t_test, list(y_test)


def bootstrap_ci(tert, evt, n_boot=2000, seed=7):
    """IC95% de las 3 tasas de conversión por tertile, remuestreando SUJETOS
    (pares tertile+evento) — bootstrap sujeto-nivel, no de las tasas agregadas."""
    rng = np.random.default_rng(seed)
    tert = np.asarray(tert); evt = np.asarray(evt)
    n = len(tert)
    # filtrar sujetos sin tertile (-1 = NaN)
    ok = tert >= 0
    tert_ok = tert[ok]; evt_ok = evt[ok]
    nn = len(tert_ok)
    rates = np.zeros((n_boot, 3))
    for b in range(n_boot):
        i = rng.integers(0, nn, nn)
        tb = tert_ok[i]; eb = evt_ok[i]
        for t in (0, 1, 2):
            m = tb == t
            rates[b, t] = eb[m].mean() if m.sum() else np.nan
    lo = np.nanpercentile(rates, 2.5, axis=0)
    hi = np.nanpercentile(rates, 97.5, axis=0)
    return lo, hi


def summary_from_tertiles(tert, evt):
    """Tasa de conversión por tertile (pooling OOF) con n y eventos."""
    rows = []
    for t in (0, 1, 2):
        idx = [i for i, x in enumerate(tert) if x == t]
        idx_ev = [i for i in idx if evt[i] == 1]
        n = len(idx); e = len(idx_ev)
        rate = (e / n) if n else float("nan")
        rows.append(dict(tertile=["bajo","medio","alto"][t], n=n, eventos=e, rate=round(rate,3)))
    return rows


def youden_metric(probe_train, y_train, probe_test, y_test):
    """Umbral Youden derivado en train, aplicado a test: sens/espec OOF.
    La métrica es sobre la probabilidad de conversión (= aquí el valor del biomarcador
    escalado; en el paper original se usó el valor de YWHAG directamente)."""
    mask_tr = ~np.isnan(probe_train)
    tr = probe_train[mask_tr]; ytr = y_train[mask_tr]
    mask_te = ~np.isnan(probe_test)
    te = probe_test[mask_te]; yte = y_test[mask_te]
    if len(np.unique(ytr)) < 2:
        return dict(youden_thr=np.nan, sens=np.nan, spec=np.nan, n_test=len(yte))
    # grid de umbrales sobre los valores únicos del train
    cands = np.unique(tr)
    best_t, best_j = cands[0], -1
    for c in cands:
        pred = (tr >= c).astype(int)
        tp = ((pred == 1) & (ytr == 1)).sum(); fn = ((pred == 0) & (ytr == 1)).sum()
        tn = ((pred == 0) & (ytr == 0)).sum(); fp = ((pred == 1) & (ytr == 0)).sum()
        sens = tp / (tp + fn) if (tp + fn) else 0
        spec = tn / (tn + fp) if (tn + fp) else 0
        j = sens + spec - 1
        if j > best_j:
            best_j, best_t = j, c
    # aplicar en test
    pred_te = (te >= best_t).astype(int)
    tp = ((pred_te == 1) & (yte == 1)).sum(); fn = ((pred_te == 0) & (yte == 1)).sum()
    tn = ((pred_te == 0) & (yte == 0)).sum(); fp = ((pred_te == 1) & (yte == 0)).sum()
    sens = tp / (tp + fn) if (tp + fn) else 0
    spec = tn / (tn + fp) if (tn + fp) else 0
    return dict(youden_thr=round(float(best_t), 3),
                sens=round(float(sens), 3), spec=round(float(spec), 3), n_test=len(yte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    log("=" * 70)
    log("08 RE-DERIVACIÓN ANIDADA — umbral YWHAG (32→45→54%)")
    log(f"seed={args.seed} folds={args.folds}")
    log("=" * 70)

    X, y, feats = load()
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    # acumuladores OOF
    tert_sel = []   # variante A (top-1 re-seleccionada en CV)
    evt_sel = []
    tert_yw = []    # variante B (YWHAG fija)
    evt_yw = []
    yw_values_test = []   # valores de YWHAG en test (para Youden B)
    yw_train_vals = []    # valores de YWHAG en train
    per_fold_top = []     # proteína top-1 elegida en cada fold (variante A)

    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y[tr], y[te]

        # ---- Variante A: re-seleccionar top-1 por AUC univariado SOLO train ----
        aucs = {f: univariate_auc(Xtr[f].values, ytr) for f in feats}
        top = max(aucs, key=aucs.get)
        per_fold_top.append((fold, top, round(aucs[top], 3)))
        tA, eA = nest_one(Xtr[top].values, ytr, Xte[top].values, yte)
        tert_sel += tA; evt_sel += eA

        # ---- Variante B: YWHAG fija (hipótesis a priori) ----
        tB, eB = nest_one(Xtr[YWHAG_CODE].values, ytr, Xte[YWHAG_CODE].values, yte)
        tert_yw += tB; evt_yw += eB
        yw_values_test += list(Xte[YWHAG_CODE].values)
        yw_train_vals += list(Xtr[YWHAG_CODE].values)

    # ---- Reporte ----
    cols = ["variante", "tertile", "n", "eventos", "rate"]
    sumA = [dict(variante="A_top1_CV", **r) for r in summary_from_tertiles(tert_sel, evt_sel)]
    sumB = [dict(variante="B_YWHAG_fija", **r) for r in summary_from_tertiles(tert_yw, evt_yw)]

    log("\n--- Variante A: proteína top-1 re-seleccionada DENTRO de cada fold ---")
    rowsA = summary_from_tertiles(tert_sel, evt_sel)
    loA, hiA = bootstrap_ci(tert_sel, evt_sel)
    for r, l, h in zip(rowsA, loA, hiA):
        log(f"  {r['tertile']:6s}: n={r['n']:3d} eventos={r['eventos']:3d} "
            f"conversión={r['rate']:.0%}  (IC95 {l:.0%}-{h:.0%})")
    log(f"  Top-1 por fold: " + ", ".join(f"fold{f}:{p}({a})" for f, p, a in per_fold_top))
    ntop = len(set(p for _, p, _ in per_fold_top))
    log(f"  {ntop} proteína(s) distinta(s) elegidas como top-1 entre folds "
        f"(inestabilidad de identidad)")

    log("\n--- Variante B: YWHAG fija (hipótesis a priori), tertiles anidados ---")
    rowsB = summary_from_tertiles(tert_yw, evt_yw)
    loB, hiB = bootstrap_ci(tert_yw, evt_yw)
    for r, l, h in zip(rowsB, loB, hiB):
        log(f"  {r['tertile']:6s}: n={r['n']:3d} eventos={r['eventos']:3d} "
            f"conversión={r['rate']:.0%}  (IC95 {l:.0%}-{h:.0%})")

    # Youden OOF (variante B - YWHAG fija): derivado en train, aplicado en test
    log("\n--- Umbral Youden OOF (YWHAG fija): derivado en train, evaluado en test ---")
    # acumular predicciones OOF de Youden por fold
    sense = []; spec = []; ntot = 0
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        res = youden_metric(X.iloc[tr][YWHAG_CODE].values, y[tr],
                            X.iloc[te][YWHAG_CODE].values, y[te])
        sense.append(res["sens"]); spec.append(res["spec"]); ntot += res["n_test"]
    log(f"  Sens OOF medio={np.nanmean(sense):.3f} (±{np.nanstd(sense):.3f}) | "
        f"Spec OOF medio={np.nanmean(spec):.3f} (±{np.nanstd(spec):.3f})  [n={ntot}]")

    log("\n--- Comparación vs. valor ORIGINAL (basado en dataset completo, SESGADO) ---")
    # recalcular el gradiente original (no anidado) para cuantificar el sesgo
    yw_all = X[YWHAG_CODE].values
    lo_orig, hi_orig = tertile_bins(yw_all)
    t_orig = [assign_tertile(v, lo_orig, hi_orig) for v in yw_all]
    e_orig = list(y)
    for r in summary_from_tertiles(t_orig, e_orig):
        label = "ORIGINAL(SESGADO)" if r["tertile"] == "bajo" else ""
        log(f"  {r['tertile']:6s}: {r['rate']:.0%}  <- {label if label else ''}")

    # guardar
    out = pd.DataFrame(sumA + sumB)[cols]
    out.to_csv("results/08_ywhag_threshold_nested.csv", index=False)
    log("\nGuardado: results/08_ywhag_threshold_nested.csv")

    # resumen plano para el paper
    log("\n===== RESUMEN HONESTO PARA EL PAPER =====")
    rB = summary_from_tertiles(tert_yw, evt_yw)
    log(f"  Gradiente YWHAG fija (anidado, OOF): "
        f"{rB[0]['rate']:.0%} → {rB[1]['rate']:.0%} → {rB[2]['rate']:.0%} "
        f"(antes: 32→45→54%)")
    rA = summary_from_tertiles(tert_sel, evt_sel)
    log(f"  Gradiente top-1 reseleccionado (anidado, OOF): "
        f"{rA[0]['rate']:.0%} → {rA[1]['rate']:.0%} → {rA[2]['rate']:.0%}")


if __name__ == "__main__":
    main()
