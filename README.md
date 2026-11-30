# Dynamic Gated Stacking for Financial Statement Manipulation Detection

## Associated Manuscript

**A Dynamic Gated Stacking Framework with a Semi-Agentic Decision-Support Layer for Detecting Simulated Depreciation Expense Manipulation under Data-Constrained Conditions**

**Authors:** Aysel Topsir, Melih Agraz, Selcuk Cebi

## Overview

This repository is intended to support the reproducibility of the experimental analyses associated with the manuscript.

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

The experimental dataset comprises 450 financial statement observations obtained from publicly disclosed financial statements of companies listed on Borsa Istanbul, covering the period 2019–2024.

- Unmodified observations (Class 0): 300
- Simulated manipulation observations (Class 1): 150
- Financial ratios: 21
- Identified company groups: 396
- Duplicate-aware validation groups: 394

The manipulated observations were generated through a controlled, expert-guided simulation procedure representing depreciation expense understatement.

The simulated observations do not constitute independently verified cases of actual financial statement fraud.

## Experimental Design

The experimental evaluation includes:


## Software Environment

The principal machine learning libraries used in the proposed hybrid framework include:

| Library | Version |
|---|---|
| scikit-learn | 1.6.1 |
| XGBoost | 3.4.1 |
| TabPFN | 10.3.0 |

TabPFN v3.5 pretrained model weights were used.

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

## Research Scope and Limitations

The experimental findings are restricted to the investigated simulated depreciation expense manipulation scenario. They should not be interpreted as evidence of detection effectiveness for independently verified financial statement fraud cases.

The semi-agentic decision-support component was not independently evaluated in terms of usability, interpretability, or its impact on analyst decisions.

## Repository Status

Experimental scripts, execution instructions, and supporting reproducibility materials are being organized for this repository.

## Contact

For research-related inquiries, please contact the corresponding author:

Aysel Topsir  
Department of Industrial Engineering  
Yildiz Technical University, Istanbul, Türkiye  
Email: aysel.topsir@std.yildiz.edu.tr
