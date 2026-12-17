# Dynamic Gated Stacking for Financial Statement Manipulation Detection

## Associated manuscript

**A Dynamic Gated Stacking Framework for Detecting Simulated Depreciation Expense Manipulation under Data-Constrained Conditions**

Authors: Aysel Topsir, Melih Agraz, Selcuk Cebi

## Overview

This repository accompanies the revised manuscript. The proposed framework combines TabPFN v3.5, XGBoost, Random Forest and Bagged Trees through observation-specific softmax gating. Duplicate-aware grouped validation is the primary evaluation protocol; earlier company-name-based grouped experiments are exploratory. Exact feature-duplicate overlap is screened by the grouping procedure, but unresolved company-name variants leave residual company-level overlap. The primary evaluation must not be interpreted as strictly company-disjoint.

## Dataset

The primary dataset comprises 450 observations derived from Borsa Istanbul financial disclosures (2019–2024): 300 unmodified and 150 expert-guided simulated manipulation observations, represented by 21 financial ratios. The validation metadata identifies 396 initial groups and 394 duplicate-aware groups. Two repetitions yield 900 out-of-fold predictions per model, not 900 independent observations.

The complementary controlled experiment comprises 150 original–manipulated scenario pairs (300 observations) derived from 149 distinct original financial statements and 144 canonical companies. Its nested validation uses company-disjoint partitions. The balanced class composition follows from the paired design and is not an estimate of real-world fraud prevalence.

**Simulated manipulation labels do not indicate actual fraud or misconduct by the identified companies.** Unmodified observations are not independently verified fraud-free. Source identifiers are provided for traceability.

## Repository structure

| Directory | Contents |
|---|---|
| [V2_clean_code](V2_clean_code/) | 18 revised notebooks and documentation |
| [V2_data](V2_data/) | Processed dataset, source-record mappings, duplicate-aware groups and locked validation partitions |
| [V2_results](V2_results/) | 13 numerical result workbooks |
| [EXP42](EXP42/) | Matched-pair and negative-control scripts, results, OOF predictions, audit records, figures and statistical post-processing |

The previous revision is preserved in the [archive-v1 branch](https://github.com/aysel-topsir/dynamic-gated-stacking-fraud-detection/tree/archive-v1). Legacy root notebooks are historical materials.

## Experimental workflow

| Experiment | Purpose |
|---|---|
| EXP29, EXP31 | Exploratory company-name-based grouped evaluation and statistics |
| EXP32 V2 | Primary duplicate-aware validation |
| EXP33 | Statistical comparisons |
| EXP35A/B | Integrity and manipulation intensity mapping |
| EXP35C/D | Held-out and retraining sensitivity |
| EXP36 | Matched false-positive rates and workload |
| EXP38/B/C | Literature baselines and threshold policies |
| EXP38D | Accounting-data audit and statistical comparisons |
| EXP40 | Calibration and calibration figure |
| EXP41 | Ablation and supplementary statistics |
| EXP42 | Complementary company-disjoint matched-pair and negative-control reproduction |

The manipulation-intensity sensitivity analyses retain the original threshold-selection grid (0.250–0.600 in increments of 0.005, plus 0.333). The primary comparative evaluation uses the subsequently extended grid (0.010–0.990 in increments of 0.005, plus 0.333). Threshold-dependent results can therefore differ even when the underlying full-dataset predicted probabilities are unchanged.

## EXP42: updated complementary experiment

The updated matched-pair publication summaries are [Table 9](EXP42/postprocessing/final/Table9_Publication.csv) and [Supplementary Table S57](EXP42/postprocessing/final/S57_Publication.csv). These supersede the corresponding earlier matched-pair summaries for the revised manuscript. They do not replace results from the 450-observation primary dataset.

For the proposed hybrid, the updated pooled ROC-AUC is 0.6762, AP is 0.7490, Brier score is 0.2062, log loss is 0.5803 and within-pair concordance is 74.00%. The complementary negative-control analyses are intended to assess behavior under invariant predictors and randomized within-pair labels; they do not establish the absence of pre-existing class differences in the unpaired primary dataset.

The EXP42 scripts, prediction-level outputs, supplementary statistics, negative-control outputs and environment records are now available under [EXP42/](EXP42/). Use the canonical publication CSVs in EXP42/postprocessing/final/ and the S58 source EXP42/results/EXP42_negative_control_metrics.csv. The root-level EXP42 publication CSV copies are superseded by these canonical paths. Consult [TABLE_TO_FILE_MAPPING.md](TABLE_TO_FILE_MAPPING.md). Additional matched input data and supporting metadata are included in the Zenodo V2 candidate; GitHub does not yet mirror every archive file.

## Data files

- ikincihile_tum.csv: processed primary dataset.
- arsiv_eslestirme_450_2024_guncel.csv: source-record mapping.
- Duplicate_Safe_Group_Mapping.csv: duplicate-aware groups.
- Locked_Duplicate_Safe_Splits.csv: primary validation partitions.
- Locked_Splits_For_Hybrid.csv: exploratory validation partitions.

Original financial statements were obtained from the Turkish Public Disclosure Platform (https://www.kap.org.tr). Raw financial archives and pretrained model weights are not distributed here.

## Software and reproducibility

Principal libraries include scikit-learn 1.6.1, XGBoost 3.4.1 and TabPFN 10.3.0. TabPFN v3.5 weights may require authentication and acceptance of applicable model terms.

```bash
pip install -r requirements.txt
```

Consult notebook-specific paths and configurations. Downstream notebooks may require intermediate outputs and additional dependencies. The supplied numerical workbooks permit inspection of results without rerunning every model.

The adapted notebooks have not been independently rerun end-to-end. EXP42 is a separate rerun of the complementary experiments; exact numerical identity with the earlier execution environment is not claimed. Full computational reproducibility has not been independently verified. The revised Zenodo V2.0.0 candidate has reserved DOI 10.5281/zenodo.25322007; publication and final manuscript reconciliation remain pending.

## Interpretation and limitations

The framework is not uniformly superior to TabPFN or simpler ensemble alternatives. Findings are restricted to the investigated simulated depreciation understatement scenario. Residual company overlap in the primary evaluation and repeated development on the same dataset may introduce optimistic performance estimates or model-selection bias. The complementary company-disjoint evaluation addresses a distinct controlled question and does not eliminate these limitations of the primary evaluation. Independent external and temporal validation remain necessary.

FraudLens (https://fraudlens.online) is an illustrative research interface, not an independently evaluated decision-support intervention.

## Citation and contact

Citation metadata identifies version 2.0.0. The version-specific Zenodo DOI will be linked as a published record after release.

Aysel Topsir  
Department of Industrial Engineering  
Yildiz Technical University, Istanbul, Türkiye  
Email: aysel.topsir@std.yildiz.edu.tr

## Remaining verification items

The initial S2–S5 baseline source workbook and notebook are not identified in the reviewed archive mapping. Primary inner splits are generated in notebooks rather than separately deposited. Final manuscript reconciliation, raw KAP verification and independent end-to-end reproduction remain outstanding. The MIT license covers original software and associated documentation; third-party source materials and financial disclosure data remain subject to their applicable rights and terms.
