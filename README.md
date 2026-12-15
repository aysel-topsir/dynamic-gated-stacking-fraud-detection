# Dynamic Gated Stacking for Financial Statement Manipulation Detection

## Associated manuscript

**A Dynamic Gated Stacking Framework for Detecting Simulated Depreciation Expense Manipulation under Data-Constrained Conditions**

Authors: Aysel Topsir, Melih Agraz, Selcuk Cebi

## Overview

This repository accompanies the revised manuscript. The proposed framework combines TabPFN v3.5, XGBoost, Random Forest and Bagged Trees through observation-specific softmax gating. Duplicate-aware grouped validation is the primary evaluation protocol; earlier firm-disjoint experiments are exploratory.

## Dataset

The primary dataset comprises 450 observations derived from Borsa Istanbul financial disclosures (2019–2024): 300 unmodified and 150 expert-guided simulated manipulation observations, represented by 21 financial ratios. The validation metadata identifies 396 initial groups and 394 duplicate-aware groups. Two repetitions yield 900 out-of-fold predictions per model, not 900 independent observations.

**Simulated manipulation labels do not indicate actual fraud or misconduct by the identified companies.** Unmodified observations are not independently verified fraud-free. Source identifiers are provided for traceability.

## Repository structure

| Directory | Contents |
|---|---|
| [V2_clean_code](V2_clean_code/) | 18 revised notebooks and documentation |
| [V2_data](V2_data/) | Processed dataset, source-record mappings, duplicate-aware groups and locked validation partitions |
| [V2_results](V2_results/) | 13 numerical result workbooks |

The previous revision is preserved in the [archive-v1 branch](https://github.com/aysel-topsir/dynamic-gated-stacking-fraud-detection/tree/archive-v1). Legacy root notebooks are historical materials.

## Experimental workflow

| Experiment | Purpose |
|---|---|
| EXP29, EXP31 | Exploratory firm-disjoint evaluation and statistics |
| EXP32 V2 | Primary duplicate-aware validation |
| EXP33 | Statistical comparisons |
| EXP35A/B | Integrity and manipulation intensity mapping |
| EXP35C/D | Held-out and retraining sensitivity |
| EXP36 | Matched false-positive rates and workload |
| EXP38/B/C | Literature baselines and threshold policies |
| EXP38D | Accounting-data audit and statistical comparisons |
| EXP40 | Calibration and calibration figure |
| EXP41 | Ablation and supplementary statistics |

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

The adapted notebooks have not been independently rerun end-to-end. This V2 repository is a work in progress: additional dependencies, complete manipulation records, complementary matched-pair controlled classification and negative-control materials remain pending. Full computational reproducibility is not yet claimed.

## Interpretation and limitations

The framework is not uniformly superior to TabPFN or simpler ensemble alternatives. Findings are restricted to the investigated simulated depreciation understatement scenario. Repeated development on the same dataset may introduce model-selection bias; independent external and temporal validation remain necessary.

FraudLens (https://fraudlens.online) is an illustrative research interface, not an independently evaluated decision-support intervention.

## Citation and contact

The citation metadata will be updated when the revised archival release is finalized.

Aysel Topsir  
Department of Industrial Engineering  
Yildiz Technical University, Istanbul, Türkiye  
Email: aysel.topsir@std.yildiz.edu.tr
