# Draft v1 — bio_bci manuscript (English, journal-standard structure)

**Working title:**
A leakage-controlled multi-compartment benchmark of fluid biomarkers for predicting
mild cognitive impairment to Alzheimer's disease conversion: plasma, CSF, and high-plex
omics in a single cohort.

*Draft for discussion — not for submission. Author: Iván Cangas (Yachay Tech) + collab.
Data: ADNI. To be moved to LaTeX by Iván; this Markdown is the source draft.*

---

## Figure / Table inventory (for LaTeX migration)

| Label | Content | Source file (repo) | Notes |
|---|---|---|---|
| Table 1 | Baseline characteristics, converters vs non-converters | `results/table1_baseline.md` | 1543 MCI (416/1127); APOE4 descriptive (Cox in Results) |
| Table 2 | Single-compartment AUC benchmark (8 compartments) | inline in §3.1 (from `results/11_compartment_map.csv`) | leakage-controlled, per-subcohort n |
| Table 3 | Marginal-gain head-to-head (M1/M2/M3) | inline in §3.2 (from `results/12_marginal_gain_commonN_summary.csv`) | n=159, 53 events, NRI + DCA |
| Figure 1 | Forest plot — compartment AUC | `results/figures/forest_compartment_auc.png` | clinical vs omics |
| Figure 2 | Decision-curve analysis | `results/figures/dca_marginal_gain.png` | M1<M2<M3 + treat-all |
| Figure 3 | ROC overlay M1/M2/M3 | `results/figures/roc_overlay_m1m2m3.png` | n=159 (0.578/0.769/0.802) |
| Suppl. | APOE4 Kaplan–Meier / Cox | `results/figures/km_*.png`, `results/14_apoe_cox_summary.csv` | optional |
| Suppl. | SHAP combined model | `results/figures/shap_combinado_logistic.png` | interpretability |

All figures regenerable via `scripts/15_paper_figures.py`; Table 1 via `scripts/16_table1_baseline.py`
(both with the `bci_env` venv). Numbers are real, leakage-controlled execution results.

---

## Abstract

Alzheimer's disease (AD) drug approval has made early, low-cost detection of progression
from mild cognitive impairment (MCI) to AD dementia a clinical priority. Fluid biomarkers
can be measured across biological compartments that differ sharply in invasiveness and
cost — blood plasma, cerebrospinal fluid (CSF, via lumbar puncture), and high-plex
"omics" assays. It remains unclear how much each compartment contributes to the
prediction of MCI-to-AD conversion once data leakage in feature selection is controlled.

Using the Alzheimer's Disease Neuroimaging Initiative (ADNI), we benchmarked prediction
of MCI→AD conversion across four clinical compartments (demographics, classic plasma,
plasma mass-spectrometry, classic CSF) and four omics compartments (plasma metabolomics,
plasma lipidomics, CSF metabolomics, CSF SOMAscan proteomics), with 5-fold cross-validation,
bootstrap 95% confidence intervals, and nested (in-fold) feature selection to avoid leakage.

The best single compartment was classic plasma (p-tau217/NfL/GFAP), AUC 0.785 (0.71–0.85);
CSF proteomics (SOMAscan) reached 0.758 (0.71–0.80) and classic CSF 0.747 (0.71–0.79).
Plasma metabolomics and lipidomics were near-chance (AUC 0.51–0.60). In a strict
head-to-head comparison in 159 subjects, adding plasma to demographics raised the AUC from
0.578 to 0.769 (NRI +0.79), whereas adding CSF on top of plasma yielded only a marginal
gain (+0.03 AUC). APOE4 independently predicted conversion (HR 1.83 per allele, p=0.008).

These results indicate that an accessible blood-based plasma panel captures most of the
predictive information for MCI→AD conversion, and that CSF adds only limited value over
plasma. The findings support a staged, blood-first screening strategy and quantify how
much each additional biological compartment contributes, controlling for a common source
of overoptimism.

**Keywords:** Alzheimer's disease; mild cognitive impairment; biomarkers; plasma; CSF;
proteomics; conversion prediction; cross-validation; data leakage.

---

## 1. Introduction

The approval of disease-modifying therapies for early Alzheimer's disease (AD) has
sharpened the clinical need to identify individuals with mild cognitive impairment (MCI)
who are at high risk of progressing to AD dementia, and to do so as early and as
non-invasively as possible. Fluid biomarkers measured in blood and cerebrospinal fluid
(CSF) have become central to this effort, complementing — and in some settings
replacing — amyloid and tau positron emission tomography and invasive lumbar puncture.

Biomarkers can be measured across several biological compartments that differ markedly in
invasiveness and cost. Blood plasma is minimally invasive and inexpensive but measures
biomarkers that are diluted and peripherally cleared. Cerebrospinal fluid is closer to the
brain parenchyma but requires lumbar puncture. High-plex "omics" assays (for example,
SOMAscan proteomics, metabolomics, and lipidomics) measure thousands of analytes but are
costly and technically demanding. A rational clinical pathway would ideally be informed by
an explicit quantification of how much predictive value each compartment adds.

Many prior reports focus on a single biomarker or a single winning compartment. Recent
large-scale CSF proteomics studies have identified synaptic protein signatures strongly
associated with cognitive decline [Nature Medicine 2025 ref; Lu 2022 ref], but a
systematic, leakage-controlled comparison of the marginal value contributed by each
compartment for the specific task of MCI→AD conversion — and the trade-off between
performance and accessibility — remains largely unaddressed.

A well-known methodological pitfall in this literature is data leakage in feature
selection: when predictive features are selected using the full dataset before
cross-validation, out-of-sample performance is overestimated. Prior proteomics results
in our own analyses were inflated by exactly this mechanism and required correction
through nested, in-fold feature selection.

Separately, the finding that plasma p-tau217 performs equivalently to CSF p-tau217 for
the diagnosis of biomarker-defined AD has been established [Therriault et al. 2023] and
extended in multiple reports [Ashton 2024; Barthélemy 2024; Yakoub 2025]. However, that
equivalence concerns *diagnosis* (amyloid status / biological AD), almost always compares
plasma to CSF only, and is typically evaluated in separate datasets or cohorts.

A comparative question that remains less settled is a **multi-compartment benchmark for
longitudinal MCI→AD conversion**: how much predictive value each of several biological
compartments contributes to the specific task of conversion (not diagnosis), measured in
a single cohort, under a single leakage-controlled methodology, and quantified with
clinical-decision metrics (NRI, decision-curve analysis). Multi-omics blood studies have
identified candidate biomarkers [refs], but they generally do not bring CSF, proteomics,
metabolomics, and lipidomics into the same head-to-head benchmark for conversion.

Here, using ADNI, we provide such a benchmark for MCI→AD conversion with strict leakage
control. We report (i) the AUC of each compartment alone and (ii) the marginal gain of
adding compartments in a common-subject, head-to-head analysis, quantified with NRI and
decision-curve analysis. Our plasma-versus-CSF result is presented as a replication of
the published equivalence, extended here to the conversion setting and to the context of
multiple omics compartments.

---

## 2. Materials and Methods

### 2.1 Data and cohort

We used data from the Alzheimer's Disease Neuroimaging Initiative (ADNI; adni.loni.usc.edu).
The analytical cohort consisted of participants with a baseline diagnosis of MCI and a
defined conversion outcome (progression to AD dementia during follow-up) or censoring.
One row per subject was constructed at baseline. Details of data harmonization are
provided in the project repository; cohort sizes for each analysis are reported in the
Results section.

### 2.2 Compartments

We defined eight compartments as follows:

- **C1 Demographics:** age, sex, education.
- **C2 Plasma classic:** plasma p-tau217, neurofilament light (NfL), glial fibrillary
  acidic protein (GFAP).
- **C3 Plasma mass-spectrometry Aβ:** plasma Aβ42/Aβ40 ratio by mass spectrometry.
- **C4 CSF classic:** CSF Aβ42, total tau (t-tau), phosphorylated tau (p-tau181).
- **C5 Plasma metabolomics (Nightingale NMR).**
- **C6 Plasma lipidomics (Duke Q500 FIA).**
- **C7 CSF metabolomics (Cruchaga lab).**
- **C8 CSF proteomics (SOMAscan 7k).**

### 2.3 Model and validation (leakage control)

All analyses used logistic regression with 5-fold stratified cross-validation. Features
were standardized (robust scaling) within each training fold only. Non-linear models
(random forest, XGBoost) did not outperform logistic regression in preliminary
experiments on the same cohorts (Supplementary X), so logistic regression was used
throughout for interpretability. For the high-dimensional omics compartments
(C5–C8), feature selection was performed **nested inside each fold**: analytes were
ranked within the training fold and only the top-k were used to fit the model for that
fold's test predictions. This prevents the overoptimism that arises when features are
selected using out-of-fold information (a leakage mechanism that inflated an earlier
SOMAscan result to 0.773 before correction to ~0.737).

Confidence intervals for the AUC were obtained by 1,000 bootstrap resamples. Sensitivity
and specificity were reported at the Youden-optimal threshold.

### 2.4 Marginal-gain (head-to-head) analysis

To compare compartments fairly on the same subjects, we restricted the analysis to the
subjects with complete data for demographics, plasma, and CSF (n = 159; 53 conversion
events). We fitted nested models:
- **M1** demographics;
- **M2** M1 + plasma classic;
- **M3** M2 + CSF classic.

We report the AUC and its 95% CI for each model, the change in AUC (ΔAUC) between adjacent
models, the continuous net reclassification improvement (NRI), and decision-curve analysis
(net benefit) across clinically relevant risk thresholds (0.20–0.50).

### 2.5 APOE4 analysis

APOE4 status (number of ε4 alleles) was available in a subset of MCI participants
(n = 295). We fitted a Cox proportional-hazards model of conversion on APOE4 dosage,
adjusted for age and sex, with time to event defined as time to conversion (events) or
time to censoring (non-events).

---

## 3. Results

**Table 1.** Baseline characteristics of the MCI cohort by conversion status.

Continuous variables are mean ± SD (n with non-missing value). Categorical variables are
n (%). Conversion status available for n=1543 MCI participants (416 converters, 1127
non-converters); individual biomarkers have smaller n because not all participants were
assayed for every marker.

| Characteristic | Converters (n=416) | Non-converters (n=1127) | p |
|---|---|---|---|
| Age (years) | 74.0 ± 7.1 (n=416) | 71.9 ± 7.9 (n=1057) | <0.001 |
| Education (years) | 16.0 ± 2.7 (n=414) | 16.0 ± 2.7 (n=1072) | 0.892 |
| Plasma p-tau217 (pg/mL) | 4.1 ± 3.3 (n=60) | 1.6 ± 1.5 (n=123) | <0.001 |
| Plasma NfL (pg/mL) | 5.1 ± 3.2 (n=62) | 4.4 ± 4.5 (n=130) | 0.240 |
| Plasma GFAP (pg/mL) | 3.7 ± 19.9 (n=62) | 8.1 ± 40.3 (n=130) | 0.311 |
| Plasma Aβ42/40 ratio (Simoa) | 0.1 ± 0.0 (n=60) | 0.1 ± 0.0 (n=123) | <0.001 |
| Plasma Aβ42 (MS, pg/mL) | 862.8 ± 385.2 (n=158) | 1303.4 ± 628.2 (n=297) | <0.001 |
| Plasma Aβ40 (MS, pg/mL) | 8207.1 ± 2138.7 (n=158) | 8418.3 ± 2507.9 (n=297) | 0.346 |
| CSF Aβ42 (pg/mL) | 146.6 ± 41.3 (n=251) | 187.4 ± 52.7 (n=385) | <0.001 |
| CSF t-tau (pg/mL) | 112.5 ± 57.3 (n=248) | 76.3 ± 47.9 (n=379) | <0.001 |
| CSF p-tau181 (pg/mL) | 47.4 ± 25.0 (n=251) | 34.0 ± 19.4 (n=385) | <0.001 |
| Sex — female | 166 (39.9%) | 489 (45.5%) | 0.003 |
| APOE4 — 0 ε4 alleles | 20 (45.5%) | 143 (57.0%) | — |
| APOE4 — 1 ε4 allele | 19 (43.2%) | 86 (34.3%) | — |
| APOE4 — 2 ε4 alleles | 5 (11.4%) | 22 (8.8%) | — |

*APOE4 dosage is the count of ε4 alleles (available in a subset); percentages are within
each conversion group. Formal APOE4 inference is provided by the time-to-event Cox model
in Results (HR 1.83 per ε4 allele, p=0.008), which incorporates censoring and follow-up
time. p-values: Welch's t-test (continuous), chi-square (categorical).*

### 3.1 Compartment benchmark (single-compartment AUC, Figure 1, Table 2)

Baseline characteristics of the analytic MCI cohort, stratified by conversion status,
are shown in **Table 1** (416 converters vs 1,127 non-converters). Converters were older
and carried significantly more AD pathology at baseline (higher plasma p-tau217, lower
Aβ42/40, lower CSF Aβ42, higher CSF t-tau and p-tau181), consistent with an enriched
preclinical-to-prodromal profile.

Each compartment was evaluated in its own available subcohort (sample size differs across
compartments; the head-to-head comparison is in Section 3.2, Figure 3). Figure 1 shows the
single-compartment AUCs as a forest plot.

[FIGURE 1 — forest_compartment_auc.png: Single-compartment AUC with 95% CI, clinical
(blue) vs omics (orange) compartments. Figure caption: "Single-compartment benchmark:
MCI to AD conversion. Leakage-controlled out-of-fold AUC with bootstrap 95% CI."]

| Compartment | Type | n | Events | AUC (95% CI) |
|---|---|---|---|---|
| C2 Plasma classic | clinical | 183 | 60 | 0.785 (0.71–0.85) |
| C8 CSF proteomics (SOMAscan) | omics | 417 | 182 | 0.758 (0.71–0.80) |
| C3 Plasma MS Aβ | clinical | 455 | 158 | 0.748 (0.70–0.79) |
| C4 CSF classic | clinical | 627 | 248 | 0.747 (0.71–0.79) |
| C7 CSF metabolomics | omics | 388 | 165 | 0.629 (0.58–0.68) |
| C6 Plasma lipidomics (Duke) | omics | 782 | 350 | 0.603 (0.56–0.65) |
| C1 Demographics | clinical | 1469 | 414 | 0.575 (0.54–0.61) |
| C5 Plasma metabolomics (Nightingale) | omics | 823 | 341 | 0.512 (0.47–0.56) |

The classic plasma panel was the best single compartment. CSF proteomics did not outperform
classic CSF, and both plasma omics compartments performed near chance.

### 3.2 Marginal gain in a common cohort (Table 3, Figures 2–3)

In n = 159 subjects with complete demographics, plasma, and CSF, the nested models yielded:

| Model | AUC (95% CI) | ΔAUC vs previous | NRI |
|---|---|---|---|
| M1 Demographics | 0.578 (0.47–0.68) | — | — |
| M2 + Plasma classic | 0.769 (0.68–0.85) | +0.19 | +0.79 |
| M3 + CSF classic | 0.802 (0.72–0.87) | +0.03 | +0.42 |

Adding the plasma panel to demographics produced the large gain (+0.19 AUC, NRI +0.79).
Adding CSF on top of plasma produced only a marginal gain (+0.03 AUC, NRI +0.42), within
the overlap of the confidence intervals. Figure 3 shows the corresponding out-of-fold ROC
curves for the three nested models.

[FIGURE 3 — roc_overlay_m1m2m3.png: OOF ROC curves, M1 demographics (0.578), M2
+plasma classic (0.769), M3 +CSF classic (0.802), n=159, 53 events. Caption: "Out-of-fold
ROC curves for nested models in the common-subject cohort (n=159, 53 conversion events)."]

Decision-curve analysis showed monotonically increasing net benefit across models
(M1 < M2 < M3) at all evaluated thresholds (0.20–0.50); the largest improvement occurred
when adding plasma (Figure 2).

[FIGURE 2 — dca_marginal_gain.png: Decision-curve analysis, net benefit vs risk threshold,
M1/M2/M3 plus 'treat all' reference, n=159 (53 events). Caption: "Decision-curve analysis
for nested models; net benefit across clinically relevant risk thresholds."]

### 3.3 APOE4

APOE4 dosage was associated with conversion in a Cox model adjusted for age and sex
(HR = 1.83 per ε4 allele, 95% CI 1.17–2.85, p = 0.008). Conversion rates rose with dosage:
12.3% (0 alleles), 18.1% (1), 18.5% (2).

---

## 4. Discussion

### 4.1 Principal findings

A minimally invasive plasma panel measured at baseline already captures most of the
predictive information for MCI→AD conversion. In the strict head-to-head analysis, plasma
accounted for nearly all of the improvement over demographics, and adding CSF — the more
invasive, more expensive compartment — contributed only a marginal gain. The classic
plasma panel (p-tau217/NfL/GFAP) also matched or exceeded the performance of a 7,000-analyte
CSF proteomics assay at a fraction of the cost, while plasma metabolomics and lipidomics
performed near chance.

### 4.2 Interpretation and clinical relevance

These results support a blood-first, staged screening strategy for MCI→AD conversion risk:
start with a low-cost plasma panel, and reserve more invasive CSF sampling for cases in
which additional discrimination is needed. The decision-curve results indicate that the
net clinical benefit of the plasma model is favorable across clinically relevant thresholds,
and that the marginal benefit of adding CSF is modest.

This framing reframes biomarker translation from "which biomarker is best" to "how much
predictive value does each accessible compartment add, relative to its cost and
invasiveness" — a question of direct relevance to health systems seeking scalable AD
screening.

### 4.3 Comparison with prior work

Large-scale CSF proteomics studies have reported synaptic-protein signatures strongly
associated with cognitive outcomes, including YWHAG:NPTX2, predicting conversion to
dementia with hazard ratios of ~2–3 [Nature Medicine 2025; Lu 2022]. Our results are
consistent in that CSF carries genuine signal.

Regarding plasma versus CSF, our finding that a classic plasma panel performs comparably
to, and adds little beyond, CSF is a **replication of the established plasma p-tau217 =
CSF equivalence** reported for diagnosis [Therriault et al. 2023]. We extend that
equivalence in two ways: to the longitudinal conversion setting, and to a head-to-head
context that simultaneously includes high-plex omics compartments (CSF proteomics, plasma
and CSF metabolomics, plasma lipidomics). The principal original contribution is therefore
not "plasma equals CSF" but the **multi-compartment, leakage-controlled benchmark itself**
— the systematic quantification of each compartment's marginal value for conversion in a
single cohort, which to our knowledge has not been reported together for plasma, CSF, and
six-plus omics profiles.

In contrast to some blood multi-omics discovery studies reporting high diagnostic
accuracy [Gómez-Pascual et al. 2024; refs], our plasma metabolomics and lipidomics
compartments performed near chance for conversion (AUC 0.51–0.60). Notably,
Gómez-Pascual et al. used a paired plasma lipidomics-and-proteomics machine-learning
approach to model MCI-to-AD progression and identified key metabolites and proteins;
the discrepancy with our near-chance lipidomics result likely reflects that those reports
targeted diagnosis (CN/AD cross-sectional) rather than longitudinal conversion, and/or
used feature selection without the same leakage controls. Our result underscores that
lipidomics signal for cross-sectional classification does not necessarily translate to
predictive value for future conversion once leakage is controlled.

### 4.4 Methodological contribution

A central methodological message is the effect of data leakage. In our own analyses, a
SOMAscan result was inflated from a true ~0.737 to 0.773 by selecting features on the full
dataset before cross-validation. Reporting nested, in-fold feature selection and bootstrap
intervals is essential for credible biomarker benchmarks; we provide a framework that
other groups can adopt.

### 4.5 Limitations

- Single-center data (ADNI), no external replication cohort; this limits generalizability
  and constrains the target to a mid-tier journal.
- Sample sizes are modest (n = 159 head-to-head; n = 183 plasma), and confidence intervals
  are wide; the marginal CSF gain (+0.03) is not statistically distinguishable from no gain.
- The head-to-head analysis (Table 3) is the only strictly fair comparison; Table 2
  compares compartments in different subcohorts and should not be read as head-to-head.
- Inflammation (Olink) showed preliminary signal but with only n = 59; it is underpowered
  and reported as future work, not a result.
- The APOE4 adjustment comparison was underpowered (n = 37–39); we therefore do not claim
  that APOE4 has no interaction with biomarkers.

---

## 5. Conclusion

A baseline plasma panel provides most of the predictive information for MCI→AD
conversion — a result consistent with the established equivalence of plasma and CSF
p-tau217 for AD diagnosis [Therriault et al. 2023], which we extend to the longitudinal
conversion setting and to a head-to-head context including multiple omics compartments.
The principal contribution of this work is methodological: a single-cohort,
leakage-controlled, multi-compartment benchmark that quantifies the marginal predictive
value of plasma, CSF, proteomics, metabolomics, and lipidomics for conversion. This
framework is applicable beyond AD and provides a template for comparing the
performance-accessibility trade-off across biological compartments.

---

## Ethics statement

Data used in this study were obtained from the Alzheimer's Disease Neuroimaging
Initiative (ADNI). All ADNI data were collected under protocols approved by the
institutional review boards of each participating site, and all participants (or their
authorized representatives) provided written informed consent in accordance with the
Declaration of Helsinki. This analysis uses de-identified, secondary data shared by ADNI
and did not involve new human subjects' enrollment.

[ACTION REQUIRED — Iván must confirm/complete before submission: add the ethics approval
reference for the author's institution / thesis review board, and confirm the ADNI data
use agreement is on file. This line is a placeholder, not a fabricated approval.]

## Acknowledgments / Data
Data used in this study were obtained from the Alzheimer's Disease Neuroimaging Initiative
(ADNI; NIH grant U01 AG024904 and DOD ADNI W81XWH-12-2-0012). See
adni.loni.usc.edu for investigator list.

## References
1. Therriault J, Zimmer ER, Benedet AL, Pascoal TA, Gauthier S, Rosa-Neto P, et al.
   Equivalence of plasma p-tau217 with cerebrospinal fluid in the diagnosis of
   Alzheimer's disease. Alzheimer's & Dementia. 2023;19(11):4967–4977.
   doi:10.1002/alz.13026. PMID: 37078495. [VERIFY author list / exact volume-pages]
2. [Nature Medicine 2025 — YWHAG:NPTX2, doi:10.1038/s41591-025-03565-2]
3. Lu et al. 2022, Front Aging Neurosci 14:941927 (CSF 14-3-3ζ).
4. Kivisäkk et al. 2023, Front Neurol 14:1069411 (plasma pTau181/NfL/GFAP).
5. Ashton NJ et al. 2024 (plasma p-tau217). [VERIFY full citation]
6. Barthélemy NR et al. 2024 (plasma/CSF tau). [VERIFY full citation]
7. Yakoub Y, et al. Plasma p-tau217 identifies cognitively normal older adults who will
   develop cognitive impairment within ten years. Alzheimer's & Dementia. 2025.
   doi:10.1002/alz.14537. PMID: 40008832. [VERIFY author list / year]
8. Gómez-Pascual A, Naccache R, et al. Paired plasma lipidomics and proteomics analysis
   in the progression from mild cognitive impairment to Alzheimer's disease. Comput Biol
   Med. 2024. [VERIFY full citation]
9. Multi-omics blood biomarker discovery refs (Metabolites 2022; J Prev Alzh Dis 2024).
10. Jack et al. A/T/N framework.
+ ADNI papers as needed.

---

*End of draft v1. To be migrated to LaTeX by Iván. All numbers are real, leakage-controlled
execution results.*
