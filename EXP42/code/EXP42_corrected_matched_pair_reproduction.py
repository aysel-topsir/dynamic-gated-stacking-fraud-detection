
import os
import sys
import json
import time
import shutil
import hashlib
import importlib.util
import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def banner(msg):
    print("\n" + "=" * 75, flush=True)
    print(msg, flush=True)
    print("=" * 75, flush=True)


ROOT = Path(sys.argv[1])
EXP = Path(sys.argv[2])
WEIGHT = Path(sys.argv[3])

DEVICE = sys.argv[4]
RUN_MATCHED = sys.argv[5] == "True"
RUN_NC = sys.argv[6] == "True"

CODE = EXP / "code"
RESULTS = EXP / "results"
LOGS = EXP / "logs"
FIGURES = EXP / "figures"
AUDIT = EXP / "audit"

MATCH = ROOT / "matched_pair_experiment"
NC = ROOT / "negative_control_experiment"
HIST = ROOT / "historical_superseded/matched_pair_experiment"

os.environ["FRAUDLENS_ROOT"] = str(EXP)

if DEVICE == "cuda":
    assert torch.cuda.is_available(), "GPU not available"

environment = {
    "python": sys.version,
    "device": DEVICE,
    "gpu": torch.cuda.get_device_name(0)
           if torch.cuda.is_available() else None,
    "packages": {}
}

for pkg in [
    "torch", "tabpfn", "scikit-learn",
    "xgboost", "numpy", "pandas",
    "scipy", "matplotlib", "openpyxl"
]:
    environment["packages"][pkg] = (
        importlib.metadata.version(pkg)
    )

(LOGS / "execution_environment.json").write_text(
    json.dumps(environment, indent=2),
    encoding="utf-8"
)

print(json.dumps(environment, indent=2))

# ============================================================
# A. LOAD AND ADAPT ORIGINAL SOURCE CODE
# ============================================================

banner("A — ORIGINAL MODEL PIPELINE")

source_file = (
    HIST / "scripts/03_run_nested_m18_experiments.py"
)

source = source_file.read_text(encoding="utf-8-sig")

# The original model, gate, candidate grid and thresholds
# are retained. Only device and execution paths are changed.

adapted = CODE / "EXP42_adapted_matched_model.py"
adapted.write_text(source, encoding="utf-8")

M = load_module("exp42_matched_model", adapted)

M.DEVICE = DEVICE
M.WEIGHT = WEIGHT
M.OUT = RESULTS

# Use a fresh cache to avoid reuse of historical predictions.
M.CACHE_ROOT = Path("/content/EXP42_FRESH_CACHE") / (
    str(time.time_ns())
)

M.CACHE_ROOT.mkdir(parents=True, exist_ok=True)

# ============================================================
# B. DATASET INTEGRITY
# ============================================================

banner("B — CORRECTED DATASET INTEGRITY")

df = pd.read_csv(
    MATCH / "data/matched_dataset_150_pairs.csv"
).sort_values("Row_ID").reset_index(drop=True)

outer = pd.read_csv(
    MATCH / "data/locked_outer_partitions_150_pairs.csv"
)

inner = pd.read_csv(
    MATCH / "data/locked_inner_partitions_150_pairs.csv"
)

df_nc = pd.read_csv(
    NC / "data/scaling_verified_dataset_150_pairs.csv"
).sort_values("Row_ID").reset_index(drop=True)

features = M.FEATS_21_NAMES

assert len(df) == 300
assert df.Pair_ID.nunique() == 150
assert df.Canonical_Company_ID.nunique() == 144

assert len(features) == 21

assert np.array_equal(
    df.Row_ID.to_numpy(),
    np.arange(300)
)

assert df.groupby("Pair_ID").size().eq(2).all()

assert df.groupby("Pair_ID")["Class"].sum().eq(1).all()

assert df.groupby("Pair_ID")[
    "Canonical_Company_ID"
].nunique().eq(1).all()

X = df[features].to_numpy(float)
X_nc = df_nc[features].to_numpy(float)

assert not np.isinf(X).any()

for column in [
    "Row_ID", "Pair_ID",
    "Canonical_Company_ID", "Class"
]:
    assert df[column].equals(df_nc[column])

assert np.allclose(
    X, X_nc,
    rtol=0, atol=0, equal_nan=True
), "Matched and NC corrected datasets differ."

dataset_audit = {
    "observations": len(df),
    "pairs": df.Pair_ID.nunique(),
    "canonical_companies": df.Canonical_Company_ID.nunique(),
    "features": len(features),
    "missing_cells": int(np.isnan(X).sum()),
    "infinite_cells": int(np.isinf(X).sum()),
    "matched_nc_dataset_identity": True,
    "class_counts": df.Class.value_counts().to_dict()
}

print(dataset_audit)

(AUDIT / "dataset_integrity.json").write_text(
    json.dumps(dataset_audit, indent=2),
    encoding="utf-8"
)

# Compare corrected input against historical input.
old_df = pd.read_csv(
    HIST / "data/matched_dataset_150_pairs.csv"
).sort_values("Row_ID").reset_index(drop=True)

assert df.Row_ID.equals(old_df.Row_ID)
assert df.Pair_ID.equals(old_df.Pair_ID)

old_X = old_df[features].to_numpy(float)

changed = ~np.isclose(
    old_X, X,
    rtol=1e-10,
    atol=1e-12,
    equal_nan=True
)

corrections = []

for i, j in zip(*np.where(changed)):
    corrections.append({
        "Row_ID": int(df.iloc[i].Row_ID),
        "Pair_ID": df.iloc[i].Pair_ID,
        "Feature": features[j],
        "Historical_Value": old_X[i, j],
        "Corrected_Value": X[i, j]
    })

pd.DataFrame(corrections).to_csv(
    AUDIT / "feature_level_correction_audit.csv",
    index=False
)

print("Changed feature cells:", len(corrections))

# ============================================================
# C. LOCKED OUTER AND INNER PARTITION AUDIT
# ============================================================

banner("C — FIRM-DISJOINT PARTITION AUDIT")

groups = df.Canonical_Company_ID.to_numpy()
pairs = df.Pair_ID.to_numpy()
y = df.Class.to_numpy(int)

split_audit = []
outer = outer[outer.Dataset == "C150"].copy()
inner = inner[inner.Dataset == "C150"].copy()

for rep in [1, 2]:

    repeat_test = []

    for fold in range(1, 6):

        part = outer[
            (outer.Repeat == rep) &
            (outer.Fold == fold)
        ]

        tr = np.sort(
            part.loc[
                part.Partition == "Train", "Row_ID"
            ].to_numpy(int)
        )

        te = np.sort(
            part.loc[
                part.Partition == "Test", "Row_ID"
            ].to_numpy(int)
        )

        assert len(tr) + len(te) == 300
        assert len(set(tr) | set(te)) == 300

        M.audit_split(tr, te, y, groups, pairs)

        repeat_test.extend(te.tolist())

        split_audit.append({
            "Level": "Outer",
            "Repeat": rep,
            "Fold": fold,
            "Inner_Fold": None,
            "Train_N": len(tr),
            "Test_N": len(te),
            "Company_Overlap": 0,
            "Pair_Overlap": 0
        })

        locked = inner[
            (inner.Outer_Repeat == rep) &
            (inner.Outer_Fold == fold)
        ]

        # The original code regenerates inner splits.
        # Require exact equality with the locked CSV.

        regenerated = M.group_splits(
            tr, X, y, groups, pairs,
            50000 + rep * 100 + fold,
            n_splits=2
        )

        for k, (ia, ib) in enumerate(regenerated, 1):

            ip = locked[locked.Inner_Fold == k]

            itr = np.sort(
                ip.loc[
                    ip.Inner_Partition == "Inner_Train",
                    "Row_ID"
                ].to_numpy(int)
            )

            iva = np.sort(
                ip.loc[
                    ip.Inner_Partition != "Inner_Train",
                    "Row_ID"
                ].to_numpy(int)
            )

            assert np.array_equal(
                itr, np.sort(tr[ia])
            ), f"Inner train mismatch R{rep} F{fold} I{k}"

            assert np.array_equal(
                iva, np.sort(tr[ib])
            ), f"Inner validation mismatch R{rep} F{fold} I{k}"

            M.audit_split(itr, iva, y, groups, pairs)

            split_audit.append({
                "Level": "Inner",
                "Repeat": rep,
                "Fold": fold,
                "Inner_Fold": k,
                "Train_N": len(itr),
                "Test_N": len(iva),
                "Company_Overlap": 0,
                "Pair_Overlap": 0
            })

    assert sorted(repeat_test) == list(range(300))

pd.DataFrame(split_audit).to_csv(
    AUDIT / "locked_partition_integrity.csv",
    index=False
)

print("Outer partitions: 10/10 verified")
print("Inner partitions: 20/20 verified")
print("Company overlap: 0")
print("Pair overlap: 0")

# ============================================================
# D. METRIC RECOMPUTATION AND COMPARISON FUNCTIONS
# ============================================================

def summarize_predictions(data, group_columns, label="Actual"):

    rows = []

    for key, sub in data.groupby(group_columns):

        if not isinstance(key, tuple):
            key = (key,)

        yt = sub[label].to_numpy(int)
        p = sub.Probability.to_numpy(float)

        pair = sub.pivot(
            index=["Repeat", "Pair_ID"],
            columns=label,
            values="Probability"
        )

        delta = pair[1] - pair[0]

        concordance = (
            (delta > 0).mean() +
            0.5 * (delta == 0).mean()
        )

        row = dict(zip(group_columns, key))

        row.update({
            "N_OOF": len(sub),
            "ROC_AUC": roc_auc_score(yt, p),
            "AP": average_precision_score(yt, p),
            "Brier": brier_score_loss(yt, p),
            "LogLoss": log_loss(yt, p, labels=[0, 1]),
            "Within_Pair_Concordance": concordance
        })

        rows.append(row)

    return pd.DataFrame(rows)


def compare_oof(ref, new, keys, prefix):

    merged = ref.merge(
        new,
        on=keys,
        suffixes=("_Reference", "_Reproduced"),
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert merged["_merge"].eq("both").all(), (
        "Reference/reproduced prediction keys differ."
    )

    merged["Probability_Abs_Difference"] = np.abs(
        merged.Probability_Reproduced -
        merged.Probability_Reference
    )

    merged.to_csv(
        RESULTS / f"{prefix}_prediction_comparison.csv",
        index=False
    )

    print(
        prefix,
        "max probability difference:",
        merged.Probability_Abs_Difference.max()
    )

    return merged


def compare_metrics(reference, reproduced, groups, name):

    result = reference.merge(
        reproduced,
        on=groups,
        suffixes=("_Reference", "_Reproduced"),
        validate="one_to_one"
    )

    for metric in [
        "ROC_AUC", "AP", "Brier",
        "LogLoss", "Within_Pair_Concordance"
    ]:
        result[metric + "_Difference"] = (
            result[metric + "_Reproduced"] -
            result[metric + "_Reference"]
        )

    result.to_csv(
        RESULTS / f"{name}.csv",
        index=False
    )

    return result

# ============================================================
# E. REFERENCE OOF VERIFICATION
# ============================================================

banner("E — REFERENCE RESULT VERIFICATION")

ref = pd.read_csv(
    MATCH / "results/02_complete_oof_predictions_corrected.csv"
)

ref_summary = summarize_predictions(
    ref, ["Suite", "Model"]
)

ref_summary.to_csv(
    AUDIT / "reference_metrics_recomputed.csv",
    index=False
)

print(
    ref_summary[
        ref_summary.Suite == "Primary_7"
    ].round(6).to_string(index=False)
)

# ============================================================
# F. FULL MATCHED-PAIR REPRODUCTION
# ============================================================

if RUN_MATCHED:

    banner("F — FULL MATCHED-PAIR RETRAINING")

    oof, configs, weights, timings = (
        M.run_dataset_experiment(
            "C150", df, outer
        )
    )

    oof.to_csv(
        RESULTS / "EXP42_reproduced_oof.csv",
        index=False
    )

    configs.to_csv(
        LOGS / "selected_configs_and_thresholds.csv",
        index=False
    )

    weights.to_csv(
        LOGS / "dynamic_gate_weights.csv",
        index=False
    )

    timings.to_csv(
        LOGS / "runtime_benchmarks.csv",
        index=False
    )

    # Recompute all nine threshold policies and ablations.
    with pd.ExcelWriter(
        RESULTS / "EXP42_model_performance.xlsx",
        engine="openpyxl"
    ) as writer:

        for suite in oof.Suite.unique():

            pooled, folds = M.summarize_suite(oof, suite)

            pooled.to_excel(
                writer,
                sheet_name=f"{suite}_Pooled"[:31],
                index=False
            )

            folds.to_excel(
                writer,
                sheet_name=f"{suite}_Folds"[:31],
                index=False
            )

    new_summary = summarize_predictions(
        oof, ["Suite", "Model"]
    )

    comparison = compare_metrics(
        ref_summary,
        new_summary,
        ["Suite", "Model"],
        "EXP42_metric_comparison"
    )

    compare_oof(
        ref,
        oof,
        ["Dataset", "Suite", "Model",
         "Repeat", "Fold", "Row_ID"],
        "EXP42"
    )

    print("\nPRIMARY MODEL COMPARISON")

    print(
        comparison[
            comparison.Suite == "Primary_7"
        ][[
            "Model",
            "ROC_AUC_Reference",
            "ROC_AUC_Reproduced",
            "ROC_AUC_Difference",
            "Brier_Difference",
            "LogLoss_Difference",
            "Within_Pair_Concordance_Difference"
        ]].round(6).to_string(index=False)
    )

else:
    oof = ref.copy()

# ============================================================
# G. REGENERATE FIGURES
# ============================================================

banner("G — FIGURE GENERATION")

primary = oof[oof.Suite == "Primary_7"].copy()

figure_prefix = "EXP42" if RUN_MATCHED else "Archived_OOF"

for figure_type in ["ROC", "PR", "Calibration"]:

    fig, ax = plt.subplots(figsize=(8, 6))

    for model, sub in primary.groupby("Model"):

        yt = sub.Actual.to_numpy(int)
        p = sub.Probability.to_numpy(float)

        if figure_type == "ROC":
            a, b, _ = roc_curve(yt, p)
            label = f"{model} ({roc_auc_score(yt, p):.4f})"

        elif figure_type == "PR":
            b, a, _ = precision_recall_curve(yt, p)
            label = f"{model} ({average_precision_score(yt,p):.4f})"

        else:
            b, a = calibration_curve(
                yt, p, n_bins=10, strategy="quantile"
            )
            label = model

        ax.plot(a, b, linewidth=1.5, label=label)

    if figure_type in ["ROC", "Calibration"]:
        ax.plot([0, 1], [0, 1], "--", color="gray")

    if figure_type == "PR":
        ax.axhline(0.5, linestyle="--", color="gray")

    labels = {
        "ROC": ("False-positive rate", "True-positive rate"),
        "PR": ("Recall", "Precision"),
        "Calibration": (
            "Mean predicted probability",
            "Observed positive proportion"
        )
    }

    ax.set_xlabel(labels[figure_type][0])
    ax.set_ylabel(labels[figure_type][1])

    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    for ext in ["png", "pdf"]:
        fig.savefig(
            FIGURES / f"{figure_prefix}_{figure_type}.{ext}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

# Within-pair probability differences

pair_results = []

for model, sub in primary.groupby("Model"):

    wide = sub.pivot(
        index=["Repeat", "Pair_ID"],
        columns="Actual",
        values="Probability"
    )

    wide["DeltaP"] = wide[1] - wide[0]
    wide["Model"] = model

    pair_results.append(wide.reset_index())

pair_df = pd.concat(pair_results, ignore_index=True)

pair_df.to_csv(
    RESULTS / "within_pair_probability_differences.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 6))

models = list(pair_df.Model.unique())

ax.boxplot(
    [
        pair_df.loc[
            pair_df.Model == m, "DeltaP"
        ].to_numpy()
        for m in models
    ],
    tick_labels=models,
    showfliers=False
)

ax.axhline(0, color="gray", linestyle="--")
ax.set_ylabel("Manipulated − original probability")
ax.tick_params(axis="x", rotation=35)

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        FIGURES / f"{figure_prefix}_Within_Pair.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# H. NEGATIVE-CONTROL INDEPENDENT REPRODUCTION
# ============================================================

banner("H — NEGATIVE-CONTROL VERIFICATION")

ref_nc = pd.read_csv(
    NC / "results/nc_oof_predictions.csv"
)

nc_ref_summary = summarize_predictions(
    ref_nc,
    ["Experiment", "Model"],
    label="Eval_Label"
)

nc_ref_summary.to_csv(
    AUDIT / "negative_control_reference_metrics.csv",
    index=False
)

if RUN_NC:

    nc_src = (
        NC / "scripts/nc_02_run_negative_controls.py"
    ).read_text(encoding="utf-8-sig")

    # Preserve original NC method, replacing only the
    # execution device.
    nc_src = nc_src.replace(
        'device="cpu"', f'device="{DEVICE}"'
    )

    nc_code = CODE / "EXP42_adapted_negative_control.py"

    nc_code.write_text(nc_src, encoding="utf-8")

    N = load_module("exp42_negative_control", nc_code)

    N.WEIGHT = WEIGHT
    N.OUT_NC = RESULTS

    # Verify deterministic randomized labels against archive.
    assignments = pd.read_csv(
        NC / "data/nc_randomized_label_assignment.csv"
    ).sort_values("Row_ID").reset_index(drop=True)

    assert assignments.Row_ID.equals(df.Row_ID)

    rng = np.random.default_rng(N.RAND_LABEL_SEED)

    flip_map = {
        pid: int(rng.integers(0, 2))
        for pid in sorted(df.Pair_ID.unique())
    }

    y_random = np.array([
        1 - int(row.Class)
        if flip_map[row.Pair_ID]
        else int(row.Class)
        for row in df.itertuples()
    ])

    assert np.array_equal(
        y_random,
        assignments.Randomized_Label.to_numpy(int)
    )

    # NC-1: Five invariant ratios.
    invariant = df[N.NC_5].copy()
    invariant["Pair_ID"] = df.Pair_ID

    for _, pair in invariant.groupby("Pair_ID"):
        assert np.allclose(
            pair[N.NC_5].iloc[0].to_numpy(float),
            pair[N.NC_5].iloc[1].to_numpy(float),
            equal_nan=True
        )

    nc1 = N.run_nc_suite(
        "NC1_Invariant5_ScalingVerified",
        df, N.NC_5, y, outer
    )

    nc1.to_csv(
        RESULTS / "EXP42_NC1_oof.csv",
        index=False
    )

    # NC-1b: Historical uncorrected invariant-feature check.
    nc1b = N.run_nc_suite(
        "NC1b_Invariant5_UnmodifiedRaw",
        old_df, N.NC_5, y, outer
    )

    nc1b.to_csv(
        RESULTS / "EXP42_NC1b_oof.csv",
        index=False
    )

    # NC-2: All features, randomized within-pair labels.
    nc2 = N.run_nc_suite(
        "NC2_WithinPairRandLabel_21Feats",
        df, N.FEATS_21, y_random, outer
    )

    nc2.to_csv(
        RESULTS / "EXP42_NC2_oof.csv",
        index=False
    )

    nc_oof = pd.concat(
        [nc1, nc1b, nc2],
        ignore_index=True
    )

    nc_oof.to_csv(
        RESULTS / "EXP42_negative_control_oof.csv",
        index=False
    )

    nc_summary = summarize_predictions(
        nc_oof,
        ["Experiment", "Model"],
        label="Eval_Label"
    )

    nc_summary.to_csv(
        RESULTS / "EXP42_negative_control_metrics.csv",
        index=False
    )

    compare_metrics(
        nc_ref_summary,
        nc_summary,
        ["Experiment", "Model"],
        "EXP42_negative_control_comparison"
    )

    compare_oof(
        ref_nc,
        nc_oof,
        ["Experiment", "Model",
         "Repeat", "Fold", "Row_ID"],
        "EXP42_NC"
    )

    # Original 10,000 company-cluster statistical tests.
    nc_stats, nc_pairs = (
        N.compute_clustered_stats_and_chance_tests(nc_oof)
    )

    with pd.ExcelWriter(
        RESULTS / "EXP42_negative_control_statistics.xlsx",
        engine="openpyxl"
    ) as writer:

        nc_stats.to_excel(
            writer,
            sheet_name="Clustered_Statistics",
            index=False
        )

        nc_pairs.to_excel(
            writer,
            sheet_name="Pair_Level_Results",
            index=False
        )

# ============================================================
# I. AUDIT STATUS
# ============================================================

status = {
    "dataset_verified": True,
    "outer_partitions_verified": 10,
    "inner_partitions_verified": 20,
    "company_overlap": 0,
    "matched_retraining_executed": RUN_MATCHED,
    "negative_control_retraining_executed": RUN_NC,
    "reference_metrics_recomputed": True,
    "device": DEVICE,
    "exact_original_environment": False,
    "raw_KAP_source_audit_completed": False,
    "primary_450_grouping_resolved": False,
    "matched_clustered_S54_S55_S57_full_reconstruction": False,
    "publication_release_approved": False
}

(AUDIT / "EXP42_execution_status.json").write_text(
    json.dumps(status, indent=2),
    encoding="utf-8"
)

banner("EXP42 EXECUTION COMPLETED")

print(json.dumps(status, indent=2))
print("Results saved to:", EXP)

