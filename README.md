# Dynamic Gated Stacking for Financial Statement Manipulation Detection

## Associated Manuscript

**A Dynamic Gated Stacking Framework with a Semi-Agentic Decision-Support Layer for Detecting Simulated Depreciation Expense Manipulation under Data-Constrained Conditions**

**Authors:** Aysel Topsir, Melih Agraz, Selcuk Cebi

## Overview

This repository supports the reproducibility of the experimental analyses associated with the manuscript.

The study investigates the detection of simulated depreciation expense manipulation under data-constrained and class-imbalanced conditions using a dynamic gated stacking framework complemented by a semi-agentic decision-support layer.

## Proposed Framework

The proposed hybrid architecture integrates four complementary base learners:

- TabPFN v3.5
- XGBoost
- Random Forest (RF)
- Bagged Trees (BT)

The main methodological components include:

- Training-only feature standardization
- Group-aware out-of-fold probability generation
- Probability-derived meta-level feature construction
- Optional correlation-based meta-level feature selection
- Observation-specific dynamic softmax gating
- Optional minimum TabPFN weight constraint
- L2-regularized binary cross-entropy optimization
- Validation-based decision threshold optimization

## Dataset

The experimental dataset comprises 450 financial statement observations derived from publicly disclosed financial statements of companies listed on Borsa Istanbul, covering the period 2019–2024.

- Unmodified observations (Class 0): 300
- Simulated manipulation observations (Class 1): 150
- Financial ratios: 21
- Identified company groups: 396
- Duplicate-aware validation groups: 394

The manipulated observations were generated through a controlled, expert-guided simulation procedure representing depreciation expense understatement.

The simulated observations do not constitute independently verified cases of actual financial statement fraud.

## Experimental Design

The experimental evaluation includes:

- Comparative evaluation of 17 baseline classifiers, including TabPFN v3.5.
- Repeated stratified and firm-disjoint cross-validation.
- Training-only preprocessing and inner-validation-based threshold selection.
- Exploratory hybrid architecture development.
- Group-aware out-of-fold probability generation.
- Dynamic gated stacking with alternative optimization configurations.
- Threshold sensitivity analysis.
- Data integrity and potential leakage auditing.
- Duplicate-aware validation.
- Cluster-based bootstrap confidence intervals and paired permutation tests.
- Holm correction for multiple statistical comparisons.
- Threshold-independent probability performance evaluation.
- Component-level ablation analysis.

## Repository Structure

The repository contains 12 Jupyter notebooks documenting the experimental workflow.

| Notebook | Description |
|---|---|
| `01_baseline_preparation.ipynb` | Conventional baseline evaluation and generation of locked firm-disjoint validation splits. |
| `02_baseline_validation_comparison.ipynb` | Comparison of conventional stratified and firm-disjoint cross-validation for 16 classifiers. |
| `03_experiment_10_tabpfn_baseline.ipynb` | Exploratory TabPFN baseline and hybrid architecture evaluation. |
| `03a_tabpfn_normal_cv.ipynb` | TabPFN v3.5 evaluation under repeated stratified cross-validation. |
| `03b_tabpfn_firm_disjoint_comparison.ipynb` | TabPFN v3.5 firm-disjoint evaluation and comparison of validation strategies. |
| `04_experiment_26_oof_generation.ipynb` | Group-aware out-of-fold probability generation and exploratory dynamic gating. |
| `05_experiment_28_constrained_gating.ipynb` | Constrained dynamic gated stacking and alternative optimization configurations. |
| `06_experiment_29_dynamic_gated_stacking.ipynb` | Development and evaluation of the M18 dynamic gated stacking architecture. |
| `07_experiment_31_statistical_validation_and_audit.ipynb` | Preliminary statistical validation, data integrity verification, and duplicate auditing. |
| `08_experiment_32_duplicate_aware_validation.ipynb` | Duplicate-aware validation of the proposed architecture and reference models. |
| `09_experiment_33_statistical_comparison.ipynb` | Paired threshold-independent statistical comparisons and combined Holm correction across 68 tests. |
| `10_experiment_34_ablation.ipynb` | Component-level ablation analysis of the M18 architecture. |
| `requirements.txt` | Principal Python software dependencies. |

## Experimental Workflow

The recommended execution sequence is:

**Stage 1 — Baseline Evaluation**

Notebook 01 generates the original locked validation splits. Notebook 02 uses these splits to compare conventional validation strategies. Notebooks 03, 03a, and 03b document the TabPFN-related baseline and exploratory evaluations. Notebook 03a must be executed before Notebook 03b.

**Stage 2 — Hybrid Model Development**

Notebooks 04, 05, and 06 correspond to Experiments 26, 28, and 29, respectively. These experiments document the generation of out-of-fold probabilities, alternative dynamic gating configurations, and the development of the M18 architecture.

**Stage 3 — Statistical Validation and Data Integrity Audit**

Notebook 07 performs preliminary statistical validation and duplicate auditing using the predictions obtained from Experiment 29.

**Stage 4 — Duplicate-Aware Validation**

Notebook 08 documents the revised validation procedure in which identified duplicate and near-duplicate observations are assigned to common validation groups.

**Stage 5 — Final Statistical Comparison**

Notebook 09 uses the completed Experiment 32 predictions and statistical test results to perform threshold-independent paired comparisons and multiple comparison correction.

**Stage 6 — Ablation Analysis**

Notebook 10 evaluates the contributions of individual components of the proposed dynamic gated stacking architecture under the duplicate-aware validation protocol.

## Software Environment

The principal machine learning libraries used in the proposed hybrid framework include:

| Library | Version |
|---|---|
| scikit-learn | 1.6.1 |
| XGBoost | 3.4.1 |
| TabPFN | 10.3.0 |

TabPFN v3.5 pretrained model weights were used.

The principal Python dependencies are listed in `requirements.txt`. Dependencies can be installed using:

`pip install -r requirements.txt`

Access to the appropriate TabPFN pretrained model weights may require authentication and acceptance of the applicable model access conditions.

## Data Availability

The original financial statements were obtained from the Turkish Public Disclosure Platform (KAP).

**Public Disclosure Platform:** https://www.kap.org.tr

The processed experimental dataset, company-level mapping files, trained model weights, prediction files, and generated experimental results are not included in this repository.

Requests concerning access to the processed research dataset may be directed to the corresponding author.

## Reproducibility

The notebooks document the experimental configurations, preprocessing procedures, model parameters, random seeds, validation strategies, threshold selection procedures, and statistical evaluation methods.

Where applicable, the original data integrity checks and checkpoint verification mechanisms are retained.

Full computational reproduction requires access to the original input files, compatible pretrained TabPFN weights, and intermediate files generated by preceding experiments.

The notebooks have been adapted for public source-code sharing. File paths and execution instructions have been adjusted, while the original experimental methodology has been retained.

The adapted notebooks have not been independently rerun end-to-end following these changes.

## FraudLens: Web-Based Decision-Support Platform

FraudLens is a research-oriented web-based platform comprising two complementary components.

### 1. Fraud Detection System

- Scenario-specific model selection
- Financial statement data entry
- Financial ratio calculation
- Predictive classification
- Risk assessment and result reporting

### 2. Semi-Agentic Decision-Support System

- Data upload and inspection
- Preprocessing recommendations
- Feature selection
- Model workflow coordination
- Structured result interpretation

The semi-agentic component supports analyst-oriented analytical tasks without functioning as an independent predictive classifier.

**Web application:** https://fraudlens.online

This repository focuses on the experimental machine learning and statistical evaluation procedures rather than the complete source code of the FraudLens web application.

## Research Scope and Limitations

The experimental findings are restricted to the investigated simulated depreciation expense manipulation scenario. They should not be interpreted as evidence of detection effectiveness for independently verified financial statement fraud cases.

The architecture development and model selection procedures are exploratory. The statistical analyses are conditional on the available experimental predictions and do not replace independent external validation.

The semi-agentic decision-support component was not independently evaluated in terms of usability, interpretability, or its impact on analyst decisions.

## Repository Status

The experimental source-code notebooks and principal software dependencies are available in this repository.

The notebooks are distributed without stored execution outputs, experimental result tables, or generated figures. The repository is intended for methodological transparency and research reproducibility, subject to the availability of the required experimental inputs.

## Contact

For research-related inquiries, please contact the corresponding author:

Aysel Topsir  
Department of Industrial Engineering  
Yildiz Technical University, Istanbul, Türkiye  
Email: aysel.topsir@std.yildiz.edu.tr
