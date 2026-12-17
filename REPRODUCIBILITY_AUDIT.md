# Reproducibility audit — revision / EXP42

**Date:** 17 December 2026  
**Scope:** A Dynamic Gated Stacking Framework for Detecting Simulated Depreciation Expense Manipulation under Data-Constrained Conditions.

This report describes recorded experimental checks and the scope of reproducibility evidence. It does not certify the entire repository as independently reproducible.

## 1. Primary dataset and grouping limitations

The primary dataset contains 450 observations (300 unmodified, 150 simulated manipulation), 21 financial ratios, 396 initial company-name-based groups and 394 duplicate-aware groups. Two repetitions of five outer folds yield 900 repeated predictions per model. The primary evaluation is duplicate-aware grouped validation, not strictly company-disjoint validation. Prior grouping audits identified unresolved company-name variants and a same-company/same-period overlap involving COMP_041 and COMP_042. Canonical grouping of the primary dataset has not been resolved in EXP42. The earlier exploratory evaluation likewise must not be described as strictly firm-disjoint.

The original decision-threshold protocol is retained for manipulation-intensity sensitivity analyses, whereas the primary comparative evaluation uses the extended grid. These analyses should not be conflated. Repeated development on the same dataset and residual company overlap may affect generalization estimates. The evaluation constitutes internal validation rather than independent external or temporal validation.

## 2. Corrected complementary dataset and locked partitions

The EXP42 execution records report 300 observations, 150 original–manipulated scenario pairs, 144 canonical companies, 21 features, 12 missing feature cells and zero infinite cells. Class counts are 150/150. The matched and negative-control input datasets were checked for identity. The feature-level correction audit records 135 changed feature cells across 12 pairs relative to the historical dataset. The earlier results are historical references rather than the publication reference for the corrected complementary experiment.

The saved partition audit records zero company and zero pair overlap in all 10 outer and 20 inner splits. These checks apply to the recorded canonical company IDs in the complementary experiment, not to the primary 450-observation experiment. The 150 pairs are manipulation scenarios, not necessarily distinct original filings.

Evidence in the EXP42 output archive:
- audit/dataset_integrity.json
- audit/feature_level_correction_audit.csv
- audit/locked_partition_integrity.csv
- audit/EXP42_execution_status.json

## 3. Rerun results and publication reference

The saved execution status records completed matched-pair and negative-control retraining and reference metric recalculation. Exact original execution-environment identity is not claimed.

| Pooled hybrid metric | Historical | EXP42 |
|---|---:|---:|
| ROC-AUC | 0.6785 | 0.6762 |
| AP | 0.7497 | 0.7490 |
| Brier | 0.2050 | 0.2062 |
| Log loss | 0.5772 | 0.5803 |
| Within-pair concordance (%) | 72.33 | 74.00 |

Both improved and worsened metrics are retained. The publication summaries for Table 9 and S54–S57 should use the updated EXP42 outputs and the subsequent statistical post-processing, not the historical predictions. S55 post-processing reports six of 30 Holm-significant comparisons, all favoring the hybrid; this does not establish universal superiority. S57 reports hybrid within-pair concordance of 74.00% (95% CI 67.69–79.87). The 600 repeated OOF predictions per model are not 600 independent observations.

Evidence: results/EXP42_metric_comparison.csv, results/EXP42_reproduced_oof.csv, Table9_Publication.csv, S54_Publication.csv, S55_Publication.csv, S56_Publication.csv and S57_Publication.csv. The initial EXP42 execution-status JSON predates subsequent statistical post-processing and explicitly records that full clustered-table reconstruction and publication approval were not completed at that execution stage.

## 4. Negative controls

NC1 and NC1b use five invariant features; all seven models yield ROC-AUC 0.5000 and within-pair concordance 50.00% to reported precision. This is a pipeline sanity check expected under identical within-pair predictors, not independent evidence of discrimination. NC2 uses randomized within-pair labels and 21 features; hybrid ROC-AUC is 0.5048 and concordance is 51.33%. These controls do not rule out systematic pre-existing differences between classes in the unpaired primary dataset.

Evidence: results/EXP42_negative_control_metrics.csv, results/EXP42_negative_control_statistics.xlsx and results/EXP42_negative_control_oof.csv.

## 5. Recorded execution environment

EXP42 ran on CUDA (Tesla T4), Python 3.13.18, torch 2.14.1+cu130, TabPFN 10.3.0, scikit-learn 1.6.1, XGBoost 3.2.0, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, matplotlib 3.10.0 and openpyxl 3.1.5. See logs/execution_environment.json. Third-party pretrained weights are not bundled; users must obtain them under applicable terms. Exact prediction identity with the historical run is not claimed.

## 6. Archive integrity and repository scope

The supplied EXP42_Reproduction_Outputs.zip was checked on 17 December 2026: ZIP CRC test passed; all 35 entries in its SHA-256 manifest matched their recorded sizes and digests (36 files including the manifest).

SHA-256 of that input ZIP:
`16378ba94a70e4a2f018ba1ae5596bd922bfa7a2fb1ced557794866fe8861974`

The SHA-256 above identifies the input reproduction archive, not a final Zenodo release. The EXP42 directory is now deposited on GitHub, including training scripts, prediction outputs, statistical post-processing, negative-control outputs, environment records and EXP42_SHA256_MANIFEST.json. Publication CSVs are under EXP42/postprocessing/final/. Paths in Sections 2–5 are relative to EXP42/ or its postprocessing/final/ directory as applicable. The Zenodo V2 archive is the designated archival location for additional supporting inputs and historical materials. This audit does not certify byte-for-byte identity between the two repositories.

## 7. Scope of verification

The primary notebooks are documented rather than independently rerun end-to-end. Primary canonical company grouping and raw KAP source-level verification are outside the completed EXP42 checks. The S2–S5 source workbook and notebook are not identified in the reviewed mapping, and primary inner partitions are generated within notebooks rather than separately stored.

**Conclusion:** The corrected complementary rerun has documented partition-integrity and execution evidence. This is a partial reproducibility audit, not approval of the final release or a claim of independent end-to-end replication. Simulated labels do not establish actual fraud by the companies concerned.

Reserved version-specific Zenodo DOI: `10.5281/zenodo.25322007`.
