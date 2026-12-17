# Table-to-file mapping (revision 2.0.0)

This file maps every table and data-derived figure in the revised manuscript and Supplementary Information to the code that produced it and the repository file (and worksheet) that holds its numerical values. It supersedes `historical_superseded/TABLE_TO_FILE_MAPPING.md`, whose table numbering predates the current revision.

**How the mapping was checked.** For each table, all decimal values printed in the LaTeX source were compared with the values stored in the listed source. The *Check* column reports how many printed values were found (layout constants such as column widths are excluded). "Recomputed" means the table is a direct summary of the listed data file and was reproduced from it.

Paths are relative to the repository root. `V2_results/` workbooks are unchanged from the primary experiments; matched-pair and negative-control results come exclusively from `EXP42/`. Files under `historical_superseded/`, `matched_pair_experiment/results/` and `supplementary_tables/` are earlier outputs and are **not** sources for the current manuscript.

---

## 1. Main manuscript

| Item | Content | Code | Source file → sheet | Check |
|---|---|---|---|---|
| Table 1 | Descriptive statistics of the 21 ratios by class (450 obs.) | — (direct summary) | `V2_data/ikincihile_tum.csv` | Recomputed: 166/168 values |
| Table 2 | Illustrative manipulation example (ALKIM, 2024 Q2) | — | Illustrative example; all values are shown in the table | — |
| Table 3 | Descriptive statistics of manipulation magnitudes (131 non-extreme obs.; threshold 87.00%) | `V2_clean_code/EXP35B_V2_intensity.ipynb` | `V2_results/EXP35B_Intensity_Mapping_V2.xlsx` → `Full_Dataset` (columns `Adjustment_TL`, `MI_Percent`); relative-intensity column also in `Descriptive_Statistics` (row `Non_Extreme`) | Recomputed: all values |
| Table 4 | Comparative performance of 12 configurations, Inner-Accuracy and Inner-FPR25 | `EXP32_V2_duplicate_aware.ipynb`, `EXP38_literature_baselines.ipynb`, `EXP38C_unified_threshold.ipynb` | `V2_results/EXP38C_Unified_Threshold_COMPLETE.xlsx` → `Summary` | 96/96 |
| Table 5 | Summary of Holm-significant paired comparisons (45 of 132) | `EXP38D_final_statistics.ipynb` | `V2_results/EXP38D_Final_Statistics_COMPLETE.xlsx` → `Significant_Holm` (45 rows); full family in `Paired_Tests_Final` | Counts verified |
| Table 6 | Operating-point and threshold comparison, extended grid | `EXP38C_unified_threshold.ipynb` | `V2_results/EXP38C_Unified_Threshold_COMPLETE.xlsx` → `Summary`, `Threshold_Audit` | 44/44 |
| Table 7 | Component-wise ablation (Panels A and B) | `EXP41_V3_ablation.ipynb`, `EXP41_supplementary_statistics.ipynb` | `V2_results/EXP41_Unified_Ablation_COMPLETE.xlsx` → `Table7`; parameter counts in `Selected_Configs` (`Params`) | 71/71 |
| Table 8 | Sensitivity to manipulation intensity (held-out and retraining) | `EXP35C_V2_heldout.ipynb`, `EXP35D_V2_retraining.ipynb` | `V2_results/EXP35C_Held_out_Results_V2.xlsx` → `Held_out_summary`; `V2_results/EXP35CD_Retrained_Results_V2.xlsx` → `Retrained_summary` | 40/40 |
| Table 9 | Matched-pair model comparison (150 pairs) | `EXP42/code/EXP42_corrected_matched_pair_reproduction.py`; `EXP42/postprocessing/finalize_tables.py` | `EXP42/postprocessing/final/Table9_Publication.csv` (full version: `Table_09_Main.csv`) | **Manuscript values outdated** (see Section 4) |
| Table 10 | Panel A: recall at identical FPR; Panel B: TP at identical investigation budgets | `EXP36_V2_matched_FPR.ipynb` | Panel A: `V2_results/EXP36_Matched_FPR_Results.xlsx` → `Exact_outer_ROC` (Mode `Held_out`, Scenario `Full`). Panel B: same workbook → `Operational_summary` (Protocol `Equal_Workload`, Mode `Held_out`, Scenario `Full`) | Panel A 46/46; Panel B all counts |
| Table A1 (appendix) | Definitions of the 21 ratios | — | `DATA_DICTIONARY.md`; `reproducibility_metadata/data_dictionary_complete.csv` | Definitions only |
| Figure 1 | Architecture of the framework | — | Schematic; no numerical data | — |
| Figure 2 | Primary vs matched-pair design | — | Schematic; point positions illustrative | — |
| Figure 3 | Reliability diagrams and predicted-probability distribution | `EXP40_calibration.ipynb`, `EXP40_calibration_figure.ipynb` | `V2_results/EXP40_Calibration_COMPLETE.xlsx` → `Reliability_Bins`, `Unique_OOF_Predictions` | Data source |
| Figures 4–6 | FraudLens interface screenshots | — | Screenshots; no numerical data | — |

---

## 2. Supplementary Information

| Item | Content | Code | Source file → sheet | Check |
|---|---|---|---|---|
| S1 | Selected K, exploratory M18 (10 outer folds) | `EXP29_exploratory.ipynb` | `V2_results/EXP29_Exploratory_Results.xlsx` → `Selected_Configs` (Model `M18_Standard_Loss_Optimized`, column `K`) | Counts verified (0:4, 7:2, 14:4) |
| S2–S5 | Initial 17-classifier baseline results (Default and Inner-F1) | — | *Not in repository* (see Section 4) | — |
| S6, Table in Fig. S1 | Exploratory M18 vs TabPFN, Inner-Accuracy | `EXP29_exploratory.ipynb` | `V2_results/EXP29_Exploratory_Results.xlsx` → `Summary` (fold means) and `CM_Total` (counts); models `M0_TabPFN`, `M18_Standard_Loss_Optimized` | All values |
| S7, S9, S13, S15 | Fold-mean classification results, Fixed-0.333 / Fixed-0.500 / Inner-Balanced / Inner-F1 | `EXP38C_unified_threshold.ipynb` | `V2_results/EXP38C_Unified_Threshold_COMPLETE.xlsx` → `Summary` | 73/73, 73/73, 72/72, 72/72 |
| S8, S10, S14, S16 | Pooled confusion counts, same four policies | `EXP38C_unified_threshold.ipynb` | `EXP38C_Unified_Threshold_COMPLETE.xlsx` → `Summary` | 25/25, 25/25, 24/24, 24/24 |
| S11, S12 | Inner-Accuracy, fold means and pooled counts | `EXP38C_unified_threshold.ipynb` | `EXP38C_Unified_Threshold_COMPLETE.xlsx` → `Summary` (also `Manuscript_Table`, `Primary_Summary`) | 72/72, 24/24 |
| S17, S18 | Inner-FPR25, fold means and pooled counts | `EXP38C_unified_threshold.ipynb` | `EXP38C_Unified_Threshold_COMPLETE.xlsx` → `Summary` (also `Inner_FPR25`) | 72/72, 24/24 |
| S19 | Threshold-independent metrics, fold means ± SD | `EXP38C_unified_threshold.ipynb` | `EXP38C_Unified_Threshold_COMPLETE.xlsx` → `Summary` | 97/97 |
| S20 | Paired comparisons, Inner-Accuracy | `EXP38D_final_statistics.ipynb` | `V2_results/EXP38D_Final_Statistics_COMPLETE.xlsx` → `Paired_Tests_Final` | 274/274 |
| S21 | Paired comparisons, Inner-FPR25 | `EXP38D_final_statistics.ipynb` | `EXP38D_Final_Statistics_COMPLETE.xlsx` → `FPR25_Paired` | 280/280 |
| S22 | Paired comparisons, probability metrics | `EXP38D_final_statistics.ipynb` | `EXP38D_Final_Statistics_COMPLETE.xlsx` → `Probability_Comparisons` | 274/274 |
| S23, S24 | Unified ablation, pooled results (Inner-Accuracy / Inner-FPR25) | `EXP41_V3_ablation.ipynb` | `V2_results/EXP41_Unified_Ablation_COMPLETE.xlsx` → `Summary` (pooled metrics derived from columns `TN`, `FP`, `FN`, `TP`) | Derived from stored counts |
| S25 | Unified ablation, fold-mean probability metrics | `EXP41_V3_ablation.ipynb` | `EXP41_Unified_Ablation_COMPLETE.xlsx` → `Summary` | 44/44 |
| S26, S27 | Paired ablation comparisons (threshold-dependent / -independent) | `EXP41_supplementary_statistics.ipynb` | `V2_results/EXP41_Supplementary_Statistical_Analysis.xlsx` → `Paired_Tests` | 148/148, 148/148 |
| S28 | Selected K, duplicate-aware full M18 | `EXP32_V2_duplicate_aware.ipynb` | `V2_results/Experiment_32_Results_COMPLETE.xlsx` → `Selected_Configs` (Model `M18_Hybrid`, column `K`) | Counts verified (0:3, 7:1, 14:6) |
| S29–S31 | Meta-level ablation, classification and probability metrics | `EXP41_V3_ablation.ipynb` | `EXP41_Unified_Ablation_COMPLETE.xlsx` → `Summary` | 17/17, 17/17, 32/32 |
| S32 | Gating complexity (trainable parameters) | `EXP41_V3_ablation.ipynb` | `EXP41_Unified_Ablation_COMPLETE.xlsx` → `Selected_Configs` (mean of `Params` by model) | Parameter means verified |
| S33–S35 | Meta-level paired comparisons | `EXP41_supplementary_statistics.ipynb` | `EXP41_Supplementary_Statistical_Analysis.xlsx` → `Paired_Tests` | 42/42 each |
| S36 | Significance summary, 60 ablation tests | `EXP41_supplementary_statistics.ipynb` | `EXP41_Supplementary_Statistical_Analysis.xlsx` → `Paired_Tests`, `Significant_Holm` | Counts verified |
| S37 | Sample composition of sensitivity scenarios | `EXP35C_V2_heldout.ipynb` | `V2_results/EXP35C_Held_out_Results_V2.xlsx` → `Scenario_Counts` | 10/10 |
| S38 | Held-out recall by intensity band | `EXP35C_V2_heldout.ipynb` | `EXP35C_Held_out_Results_V2.xlsx` → `Held_out_bands` | 16/16 |
| S39 | Comparative held-out sensitivity, 7 models | `EXP35C_V2_heldout.ipynb` | `EXP35C_Held_out_Results_V2.xlsx` → `Held_out_summary` | 350/350 |
| S40 | Comparative retraining sensitivity, 7 models | `EXP35D_V2_retraining.ipynb` | `V2_results/EXP35CD_Retrained_Results_V2.xlsx` → `Retrained_summary` | 350/350 |
| S41, S42 | Full classification metrics of the framework by scenario (Inner-Accuracy / Inner-FPR25) | `EXP35C_V2_heldout.ipynb`, `EXP35D_V2_retraining.ipynb` | `EXP35C_Held_out_Results_V2.xlsx` → `Held_out_summary`; `EXP35CD_Retrained_Results_V2.xlsx` → `Retrained_summary` | 153/153 each |
| S43 | Threshold-independent metrics by scenario | `EXP36_V2_matched_FPR.ipynb` | `V2_results/EXP36_Matched_FPR_Results.xlsx` → `Probability_metrics` | 80/80 |
| S44 | Alternative threshold policies by scenario | `EXP35C_V2_heldout.ipynb`, `EXP35D_V2_retraining.ipynb` | `Held_out_summary`; `Retrained_summary` | 83/83 |
| S45 | Validation-selected FPR targets | `EXP36_V2_matched_FPR.ipynb` | `EXP36_Matched_FPR_Results.xlsx` → `Operational_summary` (Protocol `Validation_FPR`) | 36/36 |
| S46 | Paired operational differences vs references | `EXP36_V2_matched_FPR.ipynb` | `EXP36_Matched_FPR_Results.xlsx` → `Paired_cluster_CI` | 54/54 |
| S47 | Expected outcomes per 1,000 observations by prevalence | `EXP36_V2_matched_FPR.ipynb` | `EXP36_Matched_FPR_Results.xlsx` → `Prevalence_scenarios` | 45/45 |
| S48 | Recall differences vs TabPFN at identical FPR, by scenario | `EXP36_V2_matched_FPR.ipynb` | `EXP36_Matched_FPR_Results.xlsx` → `Exact_ROC_deltas` | 60/60 |
| S49 | Paired operating-point differences vs TabPFN, by scenario | `EXP36_V2_matched_FPR.ipynb` | `EXP36_Matched_FPR_Results.xlsx` → `Paired_cluster_CI` | 90/90 |
| S50 | Comparative calibration metrics, 12 configurations | `EXP40_calibration.ipynb` | `V2_results/EXP40_Calibration_COMPLETE.xlsx` → `Calibration_Metrics` | 96/96 |
| S51 | Bootstrap CIs, calibration and probability metrics | `EXP40_calibration.ipynb` | `EXP40_Calibration_COMPLETE.xlsx` → `Bootstrap_CI` | 33/33 |
| S52 | Paired ECE differences | `EXP40_calibration.ipynb` | `EXP40_Calibration_COMPLETE.xlsx` → `Paired_Differences` | 33/33 |
| S53 | Interval-specific reliability, ten equal-width bins | `EXP40_calibration.ipynb` | `EXP40_Calibration_COMPLETE.xlsx` → `Reliability_Bins` | All bin values |
| S54 | Matched pairs: classification performance, six policies | `EXP42/code/EXP42_corrected_matched_pair_reproduction.py`; `EXP42/postprocessing/finalize_tables.py` | `EXP42/postprocessing/final/S54_Publication.csv` | 296/296 |
| S55 | Matched pairs: paired comparisons, Holm over 30 tests | `EXP42/postprocessing/run_stats.py`, `final/statistical_engine.py` | `EXP42/postprocessing/final/S55_Publication.csv` | 153/153 |
| S56 | Matched pairs: component-wise ablation (fixed / independently optimized) | `EXP42/code/EXP42_adapted_matched_model.py`; `EXP42/postprocessing/finalize_tables.py` | `EXP42/postprocessing/final/S56_Publication.csv` | 160/160 |
| S57 | Matched pairs: within-pair concordance and ΔP | `EXP42/postprocessing/run_stats.py` | `EXP42/postprocessing/final/S57_Publication.csv`, `S57a_WithinPair.csv`, `S57b_Intensity.csv` | 58/58 |
| S58 | Negative controls (invariant features; randomized within-pair labels) | `EXP42/code/EXP42_adapted_negative_control.py` | `EXP42/results/EXP42_negative_control_metrics.csv`; statistics in `EXP42/results/EXP42_negative_control_statistics.xlsx` | 29/29 |

---

## 3. Supporting data used across tables

| Content | File |
|---|---|
| Primary processed dataset (450 × 21 ratios + class) | `V2_data/ikincihile_tum.csv` |
| Source-record mapping, primary dataset | `V2_data/arsiv_eslestirme_450_2024_guncel.csv`; `reproducibility_metadata/primary_450_source_record_identifiers.csv` |
| Duplicate-aware groups (394) | `V2_data/Duplicate_Safe_Group_Mapping.csv` |
| Primary outer partitions (5 × 2) | `V2_data/Locked_Duplicate_Safe_Splits.csv` |
| Exploratory partitions | `V2_data/Locked_Splits_For_Hybrid.csv` |
| Manipulation intensity per observation | `V2_results/EXP35B_Intensity_Mapping_V2.xlsx` → `Full_Dataset`, `Intensity_Mapping` |
| Matched dataset (300 obs., 150 pairs) | `matched_pair_experiment/data/matched_dataset_150_pairs.csv` |
| Matched-pair accounting values and manipulation records | `matched_pair_experiment/data/accounting_values_and_manipulations_150_pairs.csv` |
| KAP identifiers, matched pairs | `matched_pair_experiment/data/kap_source_record_identifiers_150.csv`; `reproducibility_metadata/matched_150_kap_and_manipulation_registry.csv` |
| Matched-pair partitions (outer / inner) | `matched_pair_experiment/data/locked_outer_partitions_150_pairs.csv`, `locked_inner_partitions_150_pairs.csv` |
| Out-of-fold predictions, primary | `V2_results/Experiment_32_Results_COMPLETE.xlsx` → `OOF_Probabilities`; `EXP38C_Unified_Threshold_COMPLETE.xlsx` → `OOF_Predictions`; `EXP41_Unified_Ablation_COMPLETE.xlsx` → `OOF_Predictions`; `EXP40_Calibration_COMPLETE.xlsx` → `Unique_OOF_Predictions` |
| Out-of-fold predictions, matched pairs and negative controls | `EXP42/results/EXP42_reproduced_oof.csv`; `EXP42_NC1_oof.csv`, `EXP42_NC1b_oof.csv`, `EXP42_NC2_oof.csv` |

---

## 4. Open items before release (remove this section once resolved)

1. **Table 9.** The current manuscript still prints the pre-EXP42 values (e.g. hybrid ROC-AUC 0.6785, within-pair concordance 72.33%). The publication source above gives 0.6762 and 74.00%. The manuscript text, abstract, discussion and conclusion must be updated to `Table9_Publication.csv` and S55.
2. **S2–S5.** The initial 17-classifier baseline results (AdaBoost, Bagging, Decision Tree, Gaussian Naive Bayes, …) are not contained in any file of this package. Deposit the corresponding workbook and notebook, or state where they are archived.
3. **Primary inner partitions.** Inner validation splits for the primary experiment are generated inside the notebooks and are not stored as a separate file; only outer partitions are provided.
