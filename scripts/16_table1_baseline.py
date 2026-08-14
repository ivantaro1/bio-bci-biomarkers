#!/usr/bin/env python3
"""
bio_bci — Script 16: Table 1 (características basales de la cohorte MCI).

Genera la tabla clínica estándar que faltaba: demografía + biomarcadores baseline
en la cohorte MCI, comparando CONVERTIDORES vs NO-CONVERTIDORES:

  - Continuas: media ± SD (o mediana [IQR] si muy asimétricas -> nota)
  - Categóricas: n (%)
  - p: t-test Welch (continuas) / chi2 (categóricas)

Alertas de honestidad:
  - n distinto por biomarcador (no todos los sujetos tienen todos los marcadores).
  - Se reporta el n con dato válido en cada fila.
  - APOE4: número de alelos ε4 (0/1/2) y prevalencia de portador (≥1).

Salida:
  - results/table1_baseline.csv   (datos crudos de la tabla)
  - results/table1_baseline.md    (tabla markdown lista para pegar al draft / LaTeX)
Ejecutar con venv bci_env.
"""
import os, numpy as np, pandas as pd
from scipy import stats

BASE = "/home/ivan/papers/bio_bci"
DATA = os.path.join(BASE, "data")
RES  = os.path.join(BASE, "results")

CONT = ["age", "education", "plasma_ptau217", "plasma_nfl", "plasma_gfap",
        "plasma_abeta_ratio", "plasma_abeta42_ms", "plasma_abeta40_ms",
        "csf_abeta", "csf_ttau", "csf_ptau"]
CONT_LABEL = {
    "age": "Age (years)",
    "education": "Education (years)",
    "plasma_ptau217": "Plasma p-tau217 (pg/mL)",
    "plasma_nfl": "Plasma NfL (pg/mL)",
    "plasma_gfap": "Plasma GFAP (pg/mL)",
    "plasma_abeta_ratio": "Plasma Aβ42/40 ratio (Simoa)",
    "plasma_abeta42_ms": "Plasma Aβ42 (MS, pg/mL)",
    "plasma_abeta40_ms": "Plasma Aβ40 (MS, pg/mL)",
    "csf_abeta": "CSF Aβ42 (pg/mL)",
    "csf_ttau": "CSF t-tau (pg/mL)",
    "csf_ptau": "CSF p-tau181 (pg/mL)",
}
CAT = {"sex": "Sex (female)", "apoe4": "APOE4 dosage"}


def fmt_p(p):
    if p < 0.001: return "<0.001"
    if p < 0.01:  return f"{p:.3f}"
    return f"{p:.3f}"


def main():
    d = pd.read_csv(os.path.join(DATA, "adni_cohort.csv"))
    mci = d[d["diagnosis_baseline"] == "MCI"].copy()
    mci["outcome_conversion"] = mci["outcome_conversion"].astype(int)
    mci["sex"] = mci["sex"].map({2: "Female", 1: "Male"})

    conv = mci[mci["outcome_conversion"] == 1]
    noconv = mci[mci["outcome_conversion"] == 0]
    n_c, n_n = len(conv), len(noconv)

    rows = []
    # Total row
    rows.append({"var": "N", "label": "N", "conv": f"{n_c}", "noconv": f"{n_n}", "p": ""})

    for c, lab in CONT_LABEL.items():
        a, b = conv[c].astype(float), noconv[c].astype(float)
        na, nb = a.dropna(), b.dropna()
        t, p = stats.ttest_ind(na, nb, equal_var=False)
        rows.append({
            "var": c, "label": lab,
            "conv": f"{na.mean():.1f} ± {na.std():.1f}  (n={len(na)})",
            "noconv": f"{nb.mean():.1f} ± {nb.std():.1f}  (n={len(nb)})",
            "p": fmt_p(p),
        })

    # categoricals
    for c, lab in CAT.items():
        if c == "sex":
            ac = conv[c].dropna().astype(str)
            an = noconv[c].dropna().astype(str)
            uniq = sorted(set(ac) | set(an))
            # chi2 (2x2 sex x conversion)
            tab = pd.crosstab(pd.concat([ac, an]),
                              pd.Series(["conv"] * len(ac) + ["noconv"] * len(an)))
            p_chi = ""
            if tab.shape == (2, 2):
                p_chi = fmt_p(stats.chi2_contingency(tab)[1])
            for u in uniq:
                rows.append({
                    "var": c, "label": f"  {lab} — {u}",
                    "conv": f"{int((ac == u).sum())} ({(ac == u).mean() * 100:.1f}%)",
                    "noconv": f"{int((an == u).sum())} ({(an == u).mean() * 100:.1f}%)",
                    "p": p_chi,
                })
        else:
            # APOE4: dosaje 0/1/2 — tabla DESCRIPTIVA (sin p; el test formal es el Cox
            # time-to-event en Results, que usa tiempo+censura y da más potencia)
            aa = conv["apoe4"].dropna().astype(int)
            bb = noconv["apoe4"].dropna().astype(int)
            k = 3  # 0,1,2 alelos
            N = np.zeros(k); M = np.zeros(k)  # N=no eventos, M=eventos por nivel
            for lev in range(k):
                M[lev] = int((aa == lev).sum())   # convertidores
                N[lev] = int((bb == lev).sum())   # no-convertidores
            n_ev = M.sum(); n_ne = N.sum()
            for lev in range(k):
                rows.append({
                    "var": c, "label": f"  APOE4 — {lev} ε4 allele" + ("s" if lev != 1 else ""),
                    "conv": f"{int(M[lev])} ({(M[lev] / n_ev * 100 if n_ev else 0):.1f}%)",
                    "noconv": f"{int(N[lev])} ({(N[lev] / n_ne * 100 if n_ne else 0):.1f}%)",
                    "p": "—",
                })

    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(RES, "table1_baseline.csv"), index=False)

    # build markdown
    lines = [
        "### Table 1. Baseline characteristics of the MCI cohort by conversion status",
        "",
        f"Continuous variables are mean ± SD (n with non-missing value). Categorical variables are n (%). "
        f"Conversion status available for n={n_c+n_n} MCI participants ({n_c} converters, {n_n} non-converters); "
        "individual biomarkers have smaller n because not all participants were assayed for every marker.",
        "",
        "| Characteristic | Converters (n=%d) | Non-converters (n=%d) | p |" % (n_c, n_n),
        "|---|---|---|---|",
    ]
    for r in rows:
        label = r["label"].replace("|", "\\|")
        convc = r["conv"].replace("|", "\\|")
        noconvc = r["noconv"].replace("|", "\\|")
        p = r["p"].replace("|", "\\|")
        lines.append(f"| {label} | {convc} | {noconvc} | {p} |")
    lines.append("")
    lines.append("APOE4 dosage is the count of ε4 alleles (available in a subset); percentages are within each "
                 "conversion group. Formal APOE4 inference is provided by the time-to-event Cox model in the "
                 "Results (HR 1.83 per ε4 allele, p=0.008), which incorporates censoring and follow-up time. "
                 "p-values: Welch's t-test (continuous), chi-square (categorical).")

    md = "\n".join(lines)
    with open(os.path.join(RES, "table1_baseline.md"), "w") as f:
        f.write(md)
    print(md)
    print("\nGuardado: results/table1_baseline.csv + table1_baseline.md")


if __name__ == "__main__":
    main()
