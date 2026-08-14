# Bio-BCI — EEG/APOE Biomarkers for Alzheimer's & Cognitive Decline

**Author:** Ivan Cangas

Biomarker-oriented study linking EEG, genetics (APOE), and blood-based markers
(olink inflammation) to Alzheimer's disease and cognitive decline.

## Scope

- AD conversion risk modeling from EEG features + APOE genotype.
- Longitudinal slope analysis of EEG biomarkers.
- Compartment benchmarking (clinical vs radiomics feature source).
- Olink inflammation and APOE-stratified analyses.
- Table-1 baseline stats and publication-quality figures (forest / ROC / DCA).

## Repository layout

```
scripts/  02_build_adni_cohort.py ... 16_table1_baseline.py (15 scripts)
paper/    paper_draft_v1.md
README.md
```

ADNI and other datasets are **not** included (restricted license; ADNI does not
collect EEG — it is used here only for APOE genotype). See `02_build_adni_cohort.py`.

## Quick start

```bash
python scripts/02_build_adni_cohort.py     # build cohort
python scripts/03_predict_ad_conversion.py # conversion risk models
python scripts/15_paper_figures.py         # publication figures
```

ApOE association gives HR ≈ 1.83 in the primary analysis (see `14_apoe_biomarker.py`).
