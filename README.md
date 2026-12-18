# Preparation of Pre-Primary Staff in STEM-Related Domains: Training Needs, Digital Self-Efficacy and Numeracy Practice in TALIS Starting Strong 2024

Secondary analysis of the OECD TALIS Starting Strong 2024 staff and leader surveys (ISCED 02). The study asks how often pre-primary staff were prepared in three domains (environmental topics, digital technologies, and content areas such as numeracy and science), how often they received recent professional development (PD) in these domains, where they report training needs, and how preparation and PD relate to general self-efficacy, self-efficacy in using digital tools and everyday numeracy practice.

All estimates use the final staff weights and 92 Fay balanced repeated replication (BRR) weights. The results are associations from cross-sectional survey data, not causal effects. This repository contains the code and results of an article prepared for submission to *Education Sciences* (MDPI), section STEM Education Research; all numbers in the article come from the files in this repository.

<p align="center">
  <img src="figures/analytical_framework.png" width="760" alt="Analytical framework">
</p>

## Contents

- [Problem setting](#problem-setting)
- [Method](#method)
- [Data and analysis design](#data-and-analysis-design)
- [Results](#results)
- [Robustness and sensitivity](#robustness-and-sensitivity)
- [Repository structure](#repository-structure)
- [Running the notebooks](#running-the-notebooks)
- [Limitations](#limitations)

## Problem setting

| Item | Definition |
|---|---|
| Population | Staff working with children aged 3 to school age (ISCED 02, `IDPOP = 2`) |
| Domains | Environmental topics, digital technologies, content areas (numeracy, science) |
| Exposures | Domain covered in initial preparation (SS2G14); PD in the domain in the last 12 months (SS2G16) |
| Outcomes | Self-efficacy scale (S2SELF, standardised); numeracy-practice index from six weekly-frequency items (SS2G30A-F, standardised); digital self-efficacy (SS2G24H, standardised and high = quite a bit / a lot); moderate or high training need in each domain (SS2G19). Standardisation: mean 0 and SD 1 in the 11 main systems with every system weighted equally |
| Digital barriers to PD | Lack of digital skills (SS2G20B) and of access to digital tools (SS2G20C), agree / strongly agree |
| Setting conditions | Leader-reported lack of digital resources and of internet access (SL2G42D/E) |
| Controls | Education level, experience group, role, system fixed effects |
| Main sample | 11 systems that meet the OECD participation standards (adjudication good, fair or poor; Colombia is rated *poor* and its estimates are less certain); Germany, Ireland and Norway (insufficient) are shown separately and enter robustness check R6 |

## Method

1. **Measures.** Items are recoded to binary indicators. Preparation (SS2G14) and PD (SS2G16) items are yes/no: 1 (yes) means *covered*, 2 (no) means *not covered*. Training need (SS2G19) is on a four-point scale (1 no need, 2 low, 3 moderate, 4 high); codes 3 and 4 are coded 1 (*moderate or high need*), codes 1 and 2 are coded 0. Code 6 (*logically not applicable*) is coded 0, because it marks staff without a preparation programme or without any PD in the last 12 months, so shares refer to all staff; treating it as missing is robustness check R1. The OECD international report treats code 6 as missing (shares among staff with a programme or PD), so our preparation and PD shares are lower than the published ones, by up to 15 percentage points. Under the OECD rule our estimates reproduce OECD Table D.9.9 within 1 percentage point for 27 of 28 system estimates, and the need and digital self-efficacy shares match Table D.9.10. Missing codes 8 and 9 (items) and 9998 and 9999 (scales) are set to missing.
2. **Descriptives.** Weighted shares by system with BRR standard errors; the TALIS SS average is the unweighted mean of the system estimates, with SE = √ΣSE²/C.
3. **Models.** Pooled weighted regressions with system fixed effects and senate weights: the final and all replicate weights are rescaled so that each system has the same total weight within the estimation sample of each model (complete cases on outcome, exposures and controls):
   - M1, separate domains of preparation and PD;
   - M2, number of prepared domains (0-3) with contrasts of 3 against 0, 1 and 2;
   - M3, a term for all three domains together;
   - M4, training need (logit and linear probability model);
   - M5, digital training need with setting conditions;
   - M6, high digital self-efficacy (linear probability);
   - M1 fitted separately in every system.

   Every model is re-estimated on each replicate (WLS; IRLS for logit). Because the systems are independent samples, the main BRR variance of the pooled models is computed **system by system**: the replicates of one system are applied while the other systems keep their full-sample weights, and the squared deviations are summed over systems and replicates (`analysis.variance: by_system` in the config). Applying replicate r of every system at the same time (joint replicates) is robustness check R11. Non-convergence of logit replicate fits is counted and written to `artifacts/tables/quality/convergence_logit.csv` (0 of all replicate fits in the current run). p-values are two-sided from the normal distribution of coefficient/BRR SE. Multiple testing is controlled with Benjamini-Hochberg q-values: one family of 79 tests (73 model terms and 6 contrasts) for all reported preparation, PD, all-three and setting-condition terms of the pooled models plus the all-three contrasts (the M4 logit duplicates of the M4 linear probability models are not in the family), and one family per outcome for the system-specific models. Significance marks refer to q < .05. Seven post hoc Wald tests of coefficient differences (preparation vs. PD for need; digital vs. other domains for digital self-efficacy) form a separate family; so do the nine direct contrasts between preparation profiles and the 15 contrasts between the four groups of preparation × PD.
4. **Robustness.** The robustness checks are:
   - R1, code 6 as missing;
   - R2, no controls;
   - R3, unweighted with SE clustered by setting;
   - R4, leave one system out;
   - R5, high need only;
   - R6, all 14 systems;
   - R7, three-item numeracy index (SS2G30A/D/F);
   - R8, missing control variables as a separate category instead of complete cases;
   - R9, OECD numeracy scale S2PRONUR;
   - R10, general self-efficacy without the digital item SS2G24H;
   - R11, BRR variance with joint replicates (replicate r of all systems at once), for all 79 tests;
   - R12, extended controls (employment status, group size, share of disadvantaged children, staff per group), also with the main controls on the same smaller sample;
   - R13, outcomes standardised within each system;
   - R14, the eight preparation profiles instead of the number of domains, with direct contrasts of the full profile against environmental + content, digital + content and environmental + digital;
   - R15, each need model with all six preparation and PD indicators;
   - R16, inverse probability weighting for inclusion in the complete-case sample (ridge logit per system, factors trimmed at the 99th percentile);
   - R17, without Israel and Colombia together;
   - R18, senate weights computed on the whole main sample instead of each estimation sample.

   Also: four groups of preparation × PD per domain (neither / preparation only / PD only / both) with training need, and multi-group confirmatory factor analysis (configural, metric, scalar) of S2SELF and the numeracy index across the 11 systems (`src/talis_ss/measurement.py`).

   Diagnostics: variance inflation factors, heterogeneity of system-specific coefficients (Cochran's Q, I², DerSimonian–Laird τ²), paired within-staff differences between domains, missing-data coverage, reliability (α and ω).

## Data and analysis design

| Item | Value |
|---|---|
| Source | OECD TALIS Starting Strong 2024 public-use files: `SSGINTS2.csv` (staff), `SLGINTS2.csv` (leaders), codebook `TALIS_Starting_Strong2024_PUF.xlsx` |
| Integrity | File sizes and SHA-256 hashes in [`dataset/dataset_manifest.csv`](dataset/dataset_manifest.csv) |
| ISCED 02 sample | 16,120 staff, 3,059 settings, 3,048 leaders, 14 systems |
| Main analysis | 14,243 staff in 11 systems |
| Variance estimation | Fay BRR, k = 0.5, 92 replicates |
| Variables | Item codes, labels, missing codes and analytic coding in [`dataset/variable_map.csv`](dataset/variable_map.csv) |

## Results

Percentages for the TALIS SS average of 11 systems (SE in brackets). Source: `artifacts/tables/publication/table2_preparation_development_needs.csv`.

| Domain | Initial preparation | PD, last 12 months | Training need |
|---|---|---|---|
| Environmental topics | 75.8 (0.5) | 47.5 (0.6) | 46.6 (0.7) |
| Digital technologies | 54.5 (0.7) | 44.2 (0.7) | 58.3 (0.6) |
| Content areas | 84.5 (0.5) | 55.7 (0.8) | 53.2 (0.8) |
| All three domains | 46.4 (0.7) | 27.4 (0.8) | — |

Digital readiness, same average (`table2b_digital_readiness.csv`): high digital self-efficacy 54.0% (0.7); 62.8% (0.9) with and 42.4% (1.0) without digital initial preparation; lack of digital skills as a barrier to PD 23.8% (0.6); no access to digital tools 24.2% (0.5).

Pooled models, 11 systems; coefficients in SD units for the outcomes, percentage points / 100 for need (LPM). Source: `artifacts/tables/publication/table4_models.csv`.

| Term | Self-efficacy (M1) | Numeracy practice, 6 items (M1) | Digital self-efficacy (M1) | Need in the same domain (M4, LPM) |
|---|---|---|---|---|
| Prepared: environmental | 0.069 (0.030)* | 0.143 (0.035)*** | 0.037 (0.038) | −0.069 (0.017)*** |
| Prepared: digital | 0.168 (0.027)*** | 0.084 (0.028)** | 0.393 (0.027)*** | −0.095 (0.013)*** |
| Prepared: content areas | 0.034 (0.040) | 0.075 (0.049) | −0.094 (0.053) | −0.090 (0.023)*** |
| PD: environmental | 0.144 (0.027)*** | 0.121 (0.031)*** | −0.020 (0.033) | −0.016 (0.015) |
| PD: digital | 0.100 (0.026)*** | 0.120 (0.030)*** | 0.370 (0.031)*** | −0.012 (0.016) |
| PD: content areas | 0.065 (0.025)* | 0.195 (0.033)*** | −0.007 (0.034) | 0.003 (0.018) |
| All three domains vs none (M2) | 0.242 (0.045)*** | 0.266 (0.060)*** | 0.326 (0.050)*** | |
| N (staff, M1) | 11,585 | 11,505 | 11,538 | 11,888-12,042 |

BRR standard errors computed system by system. Benjamini-Hochberg q-values: \* q < .05, \*\* q < .01, \*\*\* q < .001. Raw p and q for every term are in `artifacts/tables/models/models_pooled.csv`.

Main findings:

- Digital technologies are the least covered domain of initial preparation (25% in Japan to 77% in Türkiye) and the domain with the highest training need.
- Staff prepared in a domain are 7-9.5 percentage points less likely to report a training need in it; no statistically significant association is detected for recent PD (95% CI −4.5 to +3.9 points in the main model). Direct Wald tests show that the preparation coefficient is lower than the PD coefficient in every domain (by 5.3, 8.3 and 9.4 points, all q ≤ .04).
- Digital preparation and digital PD are associated with about 0.4 SD higher digital self-efficacy (H5); high digital self-efficacy is reported by 62.8% of staff with digital preparation and 42.4% without it. Digital preparation is positive with q < .05 in all 11 systems (digital PD in 9), with heterogeneous size (I² = 61%). The digital coefficients exceed those of the other two domains by 0.36-0.49 SD (Wald tests, all p < .001). Content-area preparation is weakly negative for digital self-efficacy but not significant (p = .08, q = .12).
- Preparation in all three domains is associated with 0.20-0.25 SD higher self-efficacy and 0.17-0.27 SD more frequent numeracy practice than any smaller number of domains (3 vs 0, 1 and 2, all q < .001); one or two domains do not differ from none.
- The six-item numeracy index (alpha .87) replaces the three-item index (alpha .75); results agree in direction (R7).
- A leader-reported lack of digital resources is associated with higher odds of a digital training need (OR 1.32, 95% CI 1.10-1.58).
- Signs are stable across R1-R18; the joint-replicate variance (R11) changes one FDR decision out of 79 (a collinear M3 term that is not interpreted). The environmental-preparation association with self-efficacy is the weakest result (q = .04): it loses significance when Denmark or Spain is left out. IPW (R16) and senate weights on the whole sample (R18) change no significance decision; Measurement invariance: only limited evidence of metric comparability (poor configural fit) and no scalar invariance. In system-specific models for general self-efficacy, almost nothing survives the FDR correction, so the pooled associations describe an average, not a pattern in every system.

Full per-system tables are in `artifacts/tables/descriptives/` and `artifacts/tables/models/`; robustness results in `artifacts/tables/robustness/` and sensitivity results in `artifacts/tables/sensitivity/`.

## Robustness and sensitivity

| File in `artifacts/tables/sensitivity/` | Content | Article |
|---|---|---|
| `sensitivity_long.csv` | Key coefficients under R9, R10, R12, R12 sample with main controls, R13, R15-R18; M2/M3 under R1-R4, R6, R8 | Tables 7-8, S12, S15, S16 |
| `r11.csv`, `r11_fdr.csv` | Main (by-system) and joint (R11) replicate variance; all 79 tests with p and q under both estimators | Table 8, Table S7 |
| `fdr_family.csv` | The 79 tests of the pooled Benjamini-Hochberg family | Table S7 |
| `wald.csv` | Seven Wald tests of coefficient differences | Table S13 |
| `coverage.csv`, `included_excluded.csv`, `included_excluded_by_system.csv`, `structural_missing.csv` | Complete-case coverage by system and model (M1-M6), included vs. excluded staff overall and by system, codes 8 and 9 | Table S8 |
| `paired.csv` | Paired within-staff differences between domains | Table S9 |
| `vif.csv`, `corr.csv`, `heterogeneity.csv` | Collinearity and heterogeneity diagnostics | Table S10 |
| `profiles.csv`, `profile_contrasts.csv` | Eight preparation profiles (R14) and direct contrasts of the full profile | Table S11 |
| `reliability.csv` | α, ω and N of the numeracy indices, by system, 11-system and 14-system rows | Table S6 |
| `prep_pd_shares.csv`, `prep_pd_models.csv` | Four groups of preparation × PD and training need | Table S14 |
| `ipw_diagnostics.csv` | Inclusion rates and maximum IPW factors by system and model (R16) | Table S16 |
| `invariance_fit.csv`, `invariance_configural_loadings.csv` | Multi-group CFA fit and loadings | Table S17 |
| `convergence_logit.csv` | Convergence of logit replicate fits | — |

## Repository structure

```text
├── README.md
├── environment.yml              Conda environment used for all runs
├── requirements-lock.txt        Exact package versions
├── dataset/                     Data sources, file manifest with SHA-256, variable map, download instructions
├── notebooks/                   Seven executed notebooks with stored outputs
├── src/talis_ss/                Survey estimation, recoding, models, robustness, publication tables and figures
├── scripts/
│   ├── download_data.py         Downloads and verifies the OECD files
│   ├── run_analysis.py          Runs the whole pipeline without notebooks
│   └── run_sensitivity.py       Sensitivity analyses R9-R18, contrasts, measurement invariance, diagnostics
├── artifacts/
│   ├── configs/analysis.yaml    Item codes, coding rules and analysis options
│   └── tables/                  Result tables (CSV)
│       ├── quality/
│       ├── descriptives/
│       ├── models/
│       ├── robustness/
│       ├── sensitivity/         R9-R18, contrasts, invariance, diagnostics (Tables 8, S6-S17)
│       └── publication/         Main tables of the article (file numbers are pipeline numbers; see the note below)
├── tests/                       Unit tests of the survey estimators (pytest)
└── figures/                     Figures 1-10 from the pipeline and two schematic diagrams (PNG and PDF)
```

Publication table files keep the pipeline numbering: `table1_sample` = article Table 3, `table2_*` = Table 4, `table3_*` = Table 5, `table4_models` = Table 6, `table5_robustness` = Table 7. Article Table 2 (comparison with the OECD report) is text only.

| Notebook | Content |
|---|---|
| `01_data_acquisition_and_quality` | File integrity, populations, sample by system, OECD adjudication, weights, item non-response |
| `02_measures_and_analytic_sample` | Code 6 handling, binary indicators, outcome scales and reliability (6- and 3-item numeracy), digital self-efficacy, covariates, setting conditions |
| `03_preparation_development_and_needs` | Weighted shares by system and average, preparation profiles, need by preparation status, digital self-efficacy and digital barriers to PD |
| `04_regression_models` | Pooled models M1-M6, contrasts for all three domains, digital self-efficacy (H5), system-specific models |
| `05_robustness_checks` | Specifications R0-R8, leave-one-system-out stability |
| `06_publication_tables_and_figures` | Tables 1-5 and Figures 1-10 from saved outputs |
| `07_sensitivity_contrasts_and_invariance` | R9-R18, R11 for all 79 tests, profile contrasts, preparation × PD groups, IPW, measurement invariance (MGCFA), diagnostics |

The sensitivity analyses R9-R18, the Wald tests, the profile and preparation × PD contrasts, the measurement-invariance models and the diagnostics are run by `scripts/run_sensitivity.py` (about four minutes) and are not part of the notebooks. Notebook `07_sensitivity_contrasts_and_invariance` runs the same code and shows its results.

Figure files and the numbering in the article:

| Article | File in `figures/` |
|---|---|
| Figure 1 | `2_sample_size_and_adjudication_by_system` |
| Figure 2 | `data_preparation_pipeline` (schematic) |
| Figure 3 | `analytical_framework` (schematic) |
| Figure 4 | `3_item_nonresponse_by_system` |
| Figure 5 | `5_system_average_preparation_development_and_needs` |
| Figure 6 | `4_preparation_development_and_needs_by_system` |
| Figure 7 | `6_number_of_domains_in_initial_preparation` |
| Figure 8 | `7_training_need_by_initial_preparation` |
| Figure 9 | `8_associations_with_self_efficacy_and_numeracy_practice` |
| Figure 10 | `9_system_specific_associations_with_self_efficacy` |
| Figure 11 | `10_leave_one_system_out_stability` |

`1_analysis_workflow` is an overview of the pipeline that is not used in the article. Figures use Times New Roman when installed and fall back to the metric-compatible Liberation Serif.

## Running the notebooks

```bash
conda env create -f environment.yml
conda activate talis-ss2024
python scripts/download_data.py      # downloads to data/raw/ and checks SHA-256
jupyter lab                          # run notebooks 01 to 07 in order
```

Or run the pipeline without notebooks:

```bash
python scripts/run_analysis.py --config artifacts/configs/analysis.yaml
python scripts/run_analysis.py --synthetic   # synthetic data, no download needed
python scripts/run_sensitivity.py            # after run_analysis.py
pytest tests/                                # unit tests of the estimators
```

- The notebooks are stored as executed records, so all tables and figures can be inspected without running anything.
- `scripts/run_analysis.py` produces every file in `artifacts/tables/` (including `publication/`) and `figures/`; the notebooks give identical files.
- The raw OECD files are not redistributed. See [`dataset/README.md`](dataset/README.md).
- With the system-by-system replicate variance, `run_analysis.py` runs in about 2.5 minutes and `run_sensitivity.py` in about 4 minutes on a laptop CPU (16 GB RAM).

## Limitations

- Cross-sectional self-reports: associations cannot be read as effects of preparation or PD, and staff with more self-confidence may also recall more preparation.
- Germany, Ireland and Norway do not meet OECD participation standards and are excluded from the main averages and models; Colombia (adjudication *poor*) is included but its estimates are less certain.
- Israel has 33-36% item non-response on the PD and training-need items, mostly because about a quarter of staff were not administered these items. Complete-case coverage ranges from 45-52% in Israel to 87-95% in five systems; keeping staff with missing controls (R8), leaving Israel out (R4), leaving Israel and Colombia out together (R17) and inverse probability weighting (R16) change no conclusion, but missingness on the exposures is not imputed and selection on unobserved characteristics cannot be ruled out.
- Age, gender and exact years of experience are not in the public-use file; experience is available only in groups.
- Digital self-efficacy is a single item (SS2G24H) and is also part of the S2SELF scale, so the two self-efficacy outcomes overlap.
- Multi-group CFA gives only limited evidence of metric comparability and no evidence of scalar invariance of S2SELF and the numeracy index across systems; configural fit is poor and the items are treated as continuous, so pooled associations should be read with caution and levels are not compared between systems.
- Japan reports near-universal training need (90-98%), which limits within-country variation and comparability of need items.
- Preparation is measured as whether a domain was included, not its depth or quality. The content-area item covers language and the arts as well as mathematics and science, so the three domains cover only part of STEM.
- Self-efficacy is a self-reported belief, not a measure of competence.
