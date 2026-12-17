"""
Computes performance metrics, within-pair Delta_P discrimination, 10,000 company-cluster bootstrap CIs, paired permutation Holm tests, and calibration diagnostics.
"""
import os
"""
04_within_pair_stats_calibration.py
Steps 6 & 7:
  - Section 8: Within-pair discrimination analysis -> 11_within_pair_discrimination.xlsx
  - Section 9: Paired company-clustered statistical comparisons (10,000 bootstrap +
    10,000 paired cluster permutation + Holm correction + C149 vs C150 on Common-149)
    -> 12_clustered_statistical_comparisons.xlsx
  - Section 10: Calibration analysis (CITL, calibration slope/intercept, ECE uniform &
    quantile, RMSCE, MCE, Murphy Brier decomposition, reliability bin tables)
    -> 14_calibration_results.xlsx
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

BASE = Path(os.environ.get("FRAUDLENS_ROOT", Path(__file__).resolve().parents[2]))
OUT = BASE / "outputs_matched_final_149_150"

SEED = 21
EPS = 1e-8
N_BOOT = 10000
N_PERM = 10000
BATCH_SIZE = 250

PRIMARY = "M18_Hybrid"
PRIMARY_7_MODELS = [
    "TabPFN",
    "XGBoost",
    "Random_Forest",
    "Bagging",
    "Equal_Voting",
    "Static_Weighted",
    "M18_Hybrid",
]
REFERENCES = [m for m in PRIMARY_7_MODELS if m != PRIMARY]
PROB_METRICS = ["ROC_AUC", "AP", "Brier", "LogLoss"]


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    assert np.isfinite(p).all()
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.minimum(np.maximum.accumulate(p[order] * np.arange(m, 0, -1)), 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


class WeightedMetricEngine:
    """Exact vectorized weighted ROC-AUC, AP, Brier, and LogLoss (verified vs sklearn)."""

    def __init__(self, yt, probabilities):
        self.y = np.asarray(yt, dtype=int)
        self.p = np.asarray(probabilities, dtype=float)
        self.order = np.argsort(-self.p, kind="stable")
        sp = self.p[self.order]
        self.starts = np.r_[0, np.flatnonzero(sp[1:] != sp[:-1]) + 1]
        self.sy = self.y[self.order]
        self.brier_loss = (self.p - self.y) ** 2
        clipped = np.clip(self.p, EPS, 1.0 - EPS)
        self.log_losses = -(self.y * np.log(clipped) + (1 - self.y) * np.log1p(-clipped))

    def __call__(self, W):
        W = np.atleast_2d(W).astype(float)
        sw = W[:, self.order]
        pw = np.add.reduceat(sw * self.sy, self.starts, axis=1)
        nw = np.add.reduceat(sw * (1 - self.sy), self.starts, axis=1)
        tot_p = pw.sum(axis=1)
        tot_n = nw.sum(axis=1)
        tot_w = W.sum(axis=1)

        cp = np.cumsum(pw, axis=1)
        cn = np.cumsum(nw, axis=1)
        ct = cp + cn
        prec = np.divide(cp, ct, out=np.zeros_like(cp), where=ct > 0)
        rec = cp / tot_p[:, None]
        rec_prev = np.concatenate([np.zeros((len(W), 1)), rec[:, :-1]], axis=1)
        ap = np.sum((rec - rec_prev) * prec, axis=1)

        tpr = rec
        fpr = cn / tot_n[:, None]
        tpr_ext = np.concatenate([np.zeros((len(W), 1)), tpr], axis=1)
        fpr_ext = np.concatenate([np.zeros((len(W), 1)), fpr], axis=1)
        auc = np.sum(0.5 * (tpr_ext[:, 1:] + tpr_ext[:, :-1]) * (fpr_ext[:, 1:] - fpr_ext[:, :-1]), axis=1)

        brier = (W @ self.brier_loss) / tot_w
        ll = (W @ self.log_losses) / tot_w
        return np.column_stack([auc, ap, brier, ll])


def verify_metric_engine(yt, p):
    eng = WeightedMetricEngine(yt, p)
    rng = np.random.default_rng(12345)
    for w in [np.ones(len(yt)), rng.integers(0, 5, size=len(yt)).astype(float)]:
        exp = np.array([
            roc_auc_score(yt, p, sample_weight=w),
            average_precision_score(yt, p, sample_weight=w),
            brier_score_loss(yt, p, sample_weight=w),
            log_loss(yt, np.clip(p, EPS, 1.0 - EPS), sample_weight=w, labels=[0, 1]),
        ])
        got = eng(w)[0]
        np.testing.assert_allclose(got, exp, atol=1e-10, rtol=1e-10)


def build_pair_table(df_p7: pd.DataFrame, df_ds: pd.DataFrame):
    """Build pair-level Delta_P = P(Manipulated) - P(Original) table for all models & repeats."""
    ds_meta = df_ds[df_ds["Class"] == 1][
        ["Pair_ID", "Canonical_Company_ID", "Company_Name", "Reporting_Period",
         "Verified_Manipulation_Amount", "Relative_Manipulation_Intensity"]
    ].drop_duplicates("Pair_ID")

    orig = df_p7[df_p7["Actual"] == 0][["Dataset", "Model", "Repeat", "Fold", "Pair_ID", "Canonical_Company_ID", "Probability"]].rename(columns={"Probability": "P_Original"})
    manip = df_p7[df_p7["Actual"] == 1][["Dataset", "Model", "Repeat", "Fold", "Pair_ID", "Canonical_Company_ID", "Probability"]].rename(columns={"Probability": "P_Manipulated"})
    pairs = orig.merge(manip, on=["Dataset", "Model", "Repeat", "Fold", "Pair_ID", "Canonical_Company_ID"], validate="one_to_one")
    pairs = pairs.merge(ds_meta, on=["Pair_ID", "Canonical_Company_ID"], how="left")
    pairs["Delta_P"] = pairs["P_Manipulated"] - pairs["P_Original"]
    pairs["Is_Pos"] = (pairs["Delta_P"] > 1e-12).astype(float)
    pairs["Is_Tie"] = (np.abs(pairs["Delta_P"]) <= 1e-12).astype(float)
    pairs["Is_Neg"] = (pairs["Delta_P"] < -1e-12).astype(float)
    pairs["Concordance"] = pairs["Is_Pos"] + 0.5 * pairs["Is_Tie"]
    return pairs


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    cw = cw / cw[-1]
    return float(np.interp(q, cw, v))


def compute_within_pair_analysis(df_p7: pd.DataFrame, df149: pd.DataFrame, df150: pd.DataFrame):
    pairs_149 = build_pair_table(df_p7[df_p7["Dataset"] == "C149"], df149)
    pairs_150 = build_pair_table(df_p7[df_p7["Dataset"] == "C150"], df150)
    all_pairs = pd.concat([pairs_149, pairs_150], ignore_index=True)

    rng = np.random.default_rng(SEED)
    summary_rows = []

    def analyze_subset(sub_df, ds_label, scope_label, base_weights=None):
        firms, gi = np.unique(sub_df["Canonical_Company_ID"].astype(str), return_inverse=True)
        G = len(firms)
        bw = rng.multinomial(G, np.full(G, 1.0 / G), size=N_BOOT)
        obs_w = np.ones(len(sub_df)) if base_weights is None else np.asarray(base_weights, dtype=float)

        dp = sub_df["Delta_P"].to_numpy(float)
        conc = sub_df["Concordance"].to_numpy(float)
        pos = sub_df["Is_Pos"].to_numpy(float)
        tie = sub_df["Is_Tie"].to_numpy(float)
        neg = sub_df["Is_Neg"].to_numpy(float)

        tot_w = obs_w.sum()
        conc_pt = float(np.sum(obs_w * conc) / tot_w)
        pos_pt = float(np.sum(obs_w * pos) / tot_w)
        tie_pt = float(np.sum(obs_w * tie) / tot_w)
        neg_pt = float(np.sum(obs_w * neg) / tot_w)
        mean_dp = float(np.sum(obs_w * dp) / tot_w)
        q25 = weighted_quantile(dp, obs_w, 0.25)
        med_dp = weighted_quantile(dp, obs_w, 0.50)
        q75 = weighted_quantile(dp, obs_w, 0.75)

        # Vectorized cluster bootstrap for concordance, pos, mean_dp
        # Aggregate per cluster first for blazing speed!
        c_w = np.bincount(gi, weights=obs_w, minlength=G)
        c_conc = np.bincount(gi, weights=obs_w * conc, minlength=G)
        c_pos = np.bincount(gi, weights=obs_w * pos, minlength=G)
        c_dp = np.bincount(gi, weights=obs_w * dp, minlength=G)

        b_tot = bw @ c_w
        b_conc = (bw @ c_conc) / b_tot
        b_pos = (bw @ c_pos) / b_tot
        b_mean_dp = (bw @ c_dp) / b_tot

        # Median Delta_P bootstrap (2,000 draws from first 2,000 cluster draws or full 10,000)
        # Fast vectorized-ish cluster median over 2,000 draws? Let's do full 10,000 cleanly by sorting dp once!
        ord_dp = np.argsort(dp)
        dp_s = dp[ord_dp]
        gi_s = gi[ord_dp]
        ow_s = obs_w[ord_dp]
        b_med_dp = np.empty(N_BOOT, dtype=float)
        for st in range(0, N_BOOT, BATCH_SIZE):
            en = min(st + BATCH_SIZE, N_BOOT)
            W_batch = bw[st:en, gi_s] * ow_s[None, :]
            cw = np.cumsum(W_batch, axis=1)
            half = 0.5 * cw[:, -1:]
            idx_m = np.argmax(cw >= half, axis=1)
            b_med_dp[st:en] = dp_s[idx_m]

        return {
            "Dataset": ds_label,
            "Scope": scope_label,
            "Model": sub_df["Model"].iloc[0],
            "N_Pair_Evaluations": len(sub_df),
            "Effective_Weight_Sum": float(tot_w),
            "N_Company_Clusters": G,
            "Pct_DeltaP_Pos": 100.0 * pos_pt,
            "Pct_DeltaP_Pos_CI_Lo": 100.0 * float(np.quantile(b_pos, 0.025)),
            "Pct_DeltaP_Pos_CI_Hi": 100.0 * float(np.quantile(b_pos, 0.975)),
            "Pct_Ties": 100.0 * tie_pt,
            "Pct_DeltaP_Neg": 100.0 * neg_pt,
            "Concordance": conc_pt,
            "Concordance_CI_Lo": float(np.quantile(b_conc, 0.025)),
            "Concordance_CI_Hi": float(np.quantile(b_conc, 0.975)),
            "Mean_DeltaP": mean_dp,
            "Mean_DeltaP_CI_Lo": float(np.quantile(b_mean_dp, 0.025)),
            "Mean_DeltaP_CI_Hi": float(np.quantile(b_mean_dp, 0.975)),
            "Median_DeltaP": med_dp,
            "Median_DeltaP_CI_Lo": float(np.quantile(b_med_dp, 0.025)),
            "Median_DeltaP_CI_Hi": float(np.quantile(b_med_dp, 0.975)),
            "Q25_DeltaP": q25,
            "Q75_DeltaP": q75,
            "IQR_DeltaP": q75 - q25,
        }

    for scope_label in ["Repeat_1", "Repeat_2", "Combined_Both_Repeats", "Combined_EqualCompanyPeriod_Weighted"]:
        for model in PRIMARY_7_MODELS:
            msub = pairs_150[pairs_150["Model"] == model].sort_values(["Repeat", "Pair_ID"]).reset_index(drop=True)
            base_weights = None
            if scope_label.startswith("Repeat_"):
                msub = msub[msub["Repeat"] == int(scope_label[-1])].reset_index(drop=True)
            elif scope_label == "Combined_EqualCompanyPeriod_Weighted":
                base_weights = np.where(msub["Pair_ID"].isin(["COMP_041", "COMP_042"]), 0.5, 1.0)
            summary_rows.append(analyze_subset(msub, "C150", scope_label, base_weights=base_weights))

    df_wp_sum = pd.DataFrame(summary_rows)

    # Intensity-stratified within-pair concordance (C149 combined, addressing Editor Comment 1!)
    p149_comb = pairs_150.copy()
    p149_comb["Abs_Rel_Intensity_Pct"] = 100.0 * np.abs(p149_comb["Relative_Manipulation_Intensity"])
    bins = [-np.inf, 1.0, 5.0, 20.0, 82.09, np.inf]
    labels = ["<=1%", "1%-5%", "5%-20%", "20%-82.09%", ">82.09% (Extreme)"]
    p149_comb["Intensity_Band"] = pd.cut(p149_comb["Abs_Rel_Intensity_Pct"], bins=bins, labels=labels)
    strat_rows = []
    for band in labels:
        bsub = p149_comb[p149_comb["Intensity_Band"] == band]
        n_unique_pairs = bsub["Pair_ID"].nunique()
        for model in PRIMARY_7_MODELS:
            mb = bsub[bsub["Model"] == model]
            strat_rows.append({
                "Intensity_Band": band,
                "N_Unique_Pairs": n_unique_pairs,
                "N_Pair_Evals": len(mb),
                "Model": model,
                "Concordance": float(mb["Concordance"].mean()),
                "Pct_DeltaP_Pos": 100.0 * float(mb["Is_Pos"].mean()),
                "Mean_DeltaP": float(mb["Delta_P"].mean()),
                "Median_DeltaP": float(mb["Delta_P"].median()),
            })
    df_strat = pd.DataFrame(strat_rows)

    # Specific comparison of COMP_041 (+3M TL) vs COMP_042 (+10M TL) predictions
    dup_pair_view = all_pairs[all_pairs["Pair_ID"].isin(["COMP_041", "COMP_042"])].sort_values(
        ["Dataset", "Model", "Pair_ID", "Repeat"]
    )

    with pd.ExcelWriter(OUT / "11_within_pair_discrimination.xlsx", engine="openpyxl") as writer:
        df_wp_sum.to_excel(writer, sheet_name="Within_Pair_Summary", index=False)
        df_strat.to_excel(writer, sheet_name="By_Manipulation_Intensity", index=False)
        dup_pair_view.to_excel(writer, sheet_name="COMP041_vs_COMP042_Pairs", index=False)
        all_pairs.to_excel(writer, sheet_name="All_Pair_Level_DeltaP", index=False)

    print("Saved 11_within_pair_discrimination.xlsx")
    print(df_wp_sum[df_wp_sum["Scope"].isin(["Combined_Both_Repeats", "Combined_EqualCompanyPeriod_Weighted"])][
        ["Dataset", "Scope", "Model", "Concordance", "Concordance_CI_Lo", "Concordance_CI_Hi", "Mean_DeltaP", "Median_DeltaP"]
    ].round(4).to_string(index=False))
    return all_pairs, df_wp_sum


def paired_cluster_inference_block(sub_oof: pd.DataFrame, sub_pairs: pd.DataFrame, ds_label: str, n_boot=N_BOOT, n_perm=N_PERM):
    """Run 10,000 company-cluster bootstrap + 10,000 paired cluster permutation for M18 vs all 6 refs."""
    def aligned_oof(model):
        return sub_oof[sub_oof["Model"] == model].sort_values(["Repeat", "Pair_ID", "Actual"]).reset_index(drop=True)

    def aligned_pairs(model):
        return sub_pairs[sub_pairs["Model"] == model].sort_values(["Repeat", "Pair_ID"]).reset_index(drop=True)

    ref_oof = aligned_oof(PRIMARY)
    ref_pr = aligned_pairs(PRIMARY)
    y = ref_oof["Actual"].to_numpy(int)
    N = len(y)

    firm_names, gi_oof = np.unique(ref_oof["Canonical_Company_ID"].astype(str), return_inverse=True)
    firm_to_idx = {f: i for i, f in enumerate(firm_names)}
    gi_pr = np.array([firm_to_idx[str(f)] for f in ref_pr["Canonical_Company_ID"]], dtype=int)
    G = len(firm_names)
    assert G == 144

    probs = {}
    engines = {}
    concs = {}
    for m in PRIMARY_7_MODELS:
        zm = aligned_oof(m)
        assert zm[["Repeat", "Pair_ID", "Actual", "Canonical_Company_ID"]].equals(
            ref_oof[["Repeat", "Pair_ID", "Actual", "Canonical_Company_ID"]]
        )
        probs[m] = zm["Probability"].to_numpy(float)
        engines[m] = WeightedMetricEngine(y, probs[m])
        zp = aligned_pairs(m)
        assert zp[["Repeat", "Pair_ID", "Canonical_Company_ID"]].equals(
            ref_pr[["Repeat", "Pair_ID", "Canonical_Company_ID"]]
        )
        concs[m] = zp["Concordance"].to_numpy(float)

    # Verify engine exactness on M18
    verify_metric_engine(y, probs[PRIMARY])

    rng = np.random.default_rng(SEED)
    BW = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot)
    SWAPS = rng.integers(0, 2, size=(n_perm, G), dtype=np.int8)

    # Individual model bootstrap (4 prob metrics + concordance)
    boot_prob = {m: np.empty((n_boot, 4)) for m in PRIMARY_7_MODELS}
    boot_conc = {}
    c_pair_cnt = np.bincount(gi_pr, minlength=G).astype(float)
    b_pair_tot = BW @ c_pair_cnt

    for m in PRIMARY_7_MODELS:
        c_conc_sum = np.bincount(gi_pr, weights=concs[m], minlength=G)
        boot_conc[m] = (BW @ c_conc_sum) / b_pair_tot

    for st in range(0, n_boot, BATCH_SIZE):
        en = min(st + BATCH_SIZE, n_boot)
        W = BW[st:en, gi_oof]
        for m in PRIMARY_7_MODELS:
            boot_prob[m][st:en] = engines[m](W)

    indiv_rows = []
    for m in PRIMARY_7_MODELS:
        pt_prob = engines[m](np.ones(N))[0]
        pt_conc = float(concs[m].mean())
        for j, met in enumerate(PROB_METRICS):
            indiv_rows.append({
                "Dataset": ds_label, "Model": m, "Metric": met,
                "Estimate_Pooled": float(pt_prob[j]),
                "Cluster_CI95_Lo": float(np.quantile(boot_prob[m][:, j], 0.025)),
                "Cluster_CI95_Hi": float(np.quantile(boot_prob[m][:, j], 0.975)),
                "N_Bootstrap": n_boot, "N_Clusters": G, "N_Predictions": N,
            })
        indiv_rows.append({
            "Dataset": ds_label, "Model": m, "Metric": "Within_Pair_Concordance",
            "Estimate_Pooled": pt_conc,
            "Cluster_CI95_Lo": float(np.quantile(boot_conc[m], 0.025)),
            "Cluster_CI95_Hi": float(np.quantile(boot_conc[m], 0.975)),
            "N_Bootstrap": n_boot, "N_Clusters": G, "N_Predictions": len(concs[m]),
        })

    # Paired comparisons: M18_Hybrid vs all 6 reference models
    paired_rows = []
    pt_h_prob = engines[PRIMARY](np.ones(N))[0]
    pt_h_conc = float(concs[PRIMARY].mean())
    c_h_conc = np.bincount(gi_pr, weights=concs[PRIMARY], minlength=G)
    signs = 2.0 * SWAPS.astype(float) - 1.0  # in {-1, +1}

    for ref_m in REFERENCES:
        pt_b_prob = engines[ref_m](np.ones(N))[0]
        obs_d_prob = pt_h_prob - pt_b_prob
        boot_d_prob = boot_prob[PRIMARY] - boot_prob[ref_m]

        # Paired cluster permutation for 4 probabilistic metrics
        comb_y = np.r_[y, y]
        comb_p = np.r_[probs[PRIMARY], probs[ref_m]]
        comb_eng = WeightedMetricEngine(comb_y, comb_p)
        null_d_prob = np.empty((n_perm, 4))
        for st in range(0, n_perm, BATCH_SIZE):
            en = min(st + BATCH_SIZE, n_perm)
            sw = SWAPS[st:en, gi_oof].astype(float)
            Wh = np.column_stack([1.0 - sw, sw])
            Wb = np.column_stack([sw, 1.0 - sw])
            null_d_prob[st:en] = comb_eng(Wh) - comb_eng(Wb)

        p_raw_prob = (1.0 + np.sum(np.abs(null_d_prob) >= np.abs(obs_d_prob)[None, :] - 1e-12, axis=0)) / (n_perm + 1.0)

        for j, met in enumerate(PROB_METRICS):
            d_val = float(obs_d_prob[j])
            fav_m18 = (d_val > 0) if met in ("ROC_AUC", "AP") else (d_val < 0)
            paired_rows.append({
                "Dataset": ds_label, "Comparison": f"{PRIMARY} vs {ref_m}", "Reference": ref_m,
                "Metric": met, "Family": "Probabilistic_24",
                "M18_Estimate": float(pt_h_prob[j]), "Ref_Estimate": float(pt_b_prob[j]),
                "Diff_M18_minus_Ref": d_val,
                "Unadj_CI95_Lo": float(np.quantile(boot_d_prob[:, j], 0.025)),
                "Unadj_CI95_Hi": float(np.quantile(boot_d_prob[:, j], 0.975)),
                "Perm_P_Raw": float(p_raw_prob[j]),
                "Favoured_Model": "Tie" if abs(d_val) < 1e-12 else (PRIMARY if fav_m18 else ref_m),
                "N_Bootstrap": n_boot, "N_Permutation": n_perm, "N_Clusters": G,
            })

        # Within-pair concordance paired comparison
        pt_b_conc = float(concs[ref_m].mean())
        obs_d_conc = pt_h_conc - pt_b_conc
        boot_d_conc = boot_conc[PRIMARY] - boot_conc[ref_m]
        c_b_conc = np.bincount(gi_pr, weights=concs[ref_m], minlength=G)
        c_diff = c_h_conc - c_b_conc
        null_d_conc = (signs @ c_diff) / len(concs[PRIMARY])
        p_raw_conc = float((1.0 + np.sum(np.abs(null_d_conc) >= abs(obs_d_conc) - 1e-12)) / (n_perm + 1.0))

        paired_rows.append({
            "Dataset": ds_label, "Comparison": f"{PRIMARY} vs {ref_m}", "Reference": ref_m,
            "Metric": "Within_Pair_Concordance", "Family": "Concordance_6",
            "M18_Estimate": pt_h_conc, "Ref_Estimate": pt_b_conc,
            "Diff_M18_minus_Ref": float(obs_d_conc),
            "Unadj_CI95_Lo": float(np.quantile(boot_d_conc, 0.025)),
            "Unadj_CI95_Hi": float(np.quantile(boot_d_conc, 0.975)),
            "Perm_P_Raw": p_raw_conc,
            "Favoured_Model": "Tie" if abs(obs_d_conc) < 1e-12 else (PRIMARY if obs_d_conc > 0 else ref_m),
            "N_Bootstrap": n_boot, "N_Permutation": n_perm, "N_Clusters": G,
        })

    df_paired = pd.DataFrame(paired_rows)
    # Apply Holm correction by clearly defined family AND combined 30-test family
    df_paired["Perm_P_Holm_Family"] = np.nan
    for fam, idx_f in df_paired.groupby("Family").groups.items():
        df_paired.loc[idx_f, "Perm_P_Holm_Family"] = holm_adjust(df_paired.loc[idx_f, "Perm_P_Raw"].to_numpy())
    df_paired["Perm_P_Holm_All30"] = holm_adjust(df_paired["Perm_P_Raw"].to_numpy())
    df_paired["Sig_Holm_Family_05"] = df_paired["Perm_P_Holm_Family"] < 0.05
    df_paired["Sig_Holm_All30_05"] = df_paired["Perm_P_Holm_All30"] < 0.05
    return pd.DataFrame(indiv_rows), df_paired


def compare_c149_vs_c150_common149(df_p7: pd.DataFrame, all_pairs: pd.DataFrame):
    """Paired cluster inference comparing C150-trained vs C149-trained on the exact common 149 pairs."""
    oof149 = df_p7[df_p7["Dataset"] == "C149"].copy()
    oof150_c = df_p7[(df_p7["Dataset"] == "C150") & (df_p7["Pair_ID"] != "COMP_042")].copy()
    oof150_all = df_p7[df_p7["Dataset"] == "C150"].copy()

    pr149 = all_pairs[all_pairs["Dataset"] == "C149"].copy()
    pr150_c = all_pairs[(all_pairs["Dataset"] == "C150") & (all_pairs["Pair_ID"] != "COMP_042")].copy()
    pr150_all = all_pairs[all_pairs["Dataset"] == "C150"].copy()

    rng = np.random.default_rng(SEED + 99)
    rows = []

    ref = oof149[oof149["Model"] == PRIMARY].sort_values(["Repeat", "Pair_ID", "Actual"]).reset_index(drop=True)
    ref_p = pr149[pr149["Model"] == PRIMARY].sort_values(["Repeat", "Pair_ID"]).reset_index(drop=True)
    y = ref["Actual"].to_numpy(int)
    N = len(y)
    firms, gi_oof = np.unique(ref["Canonical_Company_ID"].astype(str), return_inverse=True)
    firm_to_idx = {f: i for i, f in enumerate(firms)}
    gi_pr = np.array([firm_to_idx[str(f)] for f in ref_p["Canonical_Company_ID"]], dtype=int)
    G = len(firms)

    BW = rng.multinomial(G, np.full(G, 1.0 / G), size=N_BOOT)
    SWAPS = rng.integers(0, 2, size=(N_PERM, G), dtype=np.int8)
    signs = 2.0 * SWAPS.astype(float) - 1.0
    c_pair_cnt = np.bincount(gi_pr, minlength=G).astype(float)
    b_pair_tot = BW @ c_pair_cnt

    for model in PRIMARY_7_MODELS:
        z149 = oof149[oof149["Model"] == model].sort_values(["Repeat", "Pair_ID", "Actual"]).reset_index(drop=True)
        z150c = oof150_c[oof150_c["Model"] == model].sort_values(["Repeat", "Pair_ID", "Actual"]).reset_index(drop=True)
        z150a = oof150_all[oof150_all["Model"] == model].sort_values(["Repeat", "Pair_ID", "Actual"]).reset_index(drop=True)
        assert z149[["Repeat", "Pair_ID", "Actual"]].equals(z150c[["Repeat", "Pair_ID", "Actual"]])

        p149 = z149["Probability"].to_numpy(float)
        p150c = z150c["Probability"].to_numpy(float)
        p150a = z150a["Probability"].to_numpy(float)
        y150a = z150a["Actual"].to_numpy(int)

        e149 = WeightedMetricEngine(y, p149)
        e150c = WeightedMetricEngine(y, p150c)
        e150a = WeightedMetricEngine(y150a, p150a)

        pt149 = e149(np.ones(N))[0]
        pt150c = e150c(np.ones(N))[0]
        pt150a = e150a(np.ones(len(y150a)))[0]

        # Bootstrap on common 149 pairs
        b_diff = np.empty((N_BOOT, 4))
        for st in range(0, N_BOOT, BATCH_SIZE):
            en = min(st + BATCH_SIZE, N_BOOT)
            W = BW[st:en, gi_oof]
            b_diff[st:en] = e150c(W) - e149(W)

        # Permutation on common 149 pairs
        comb_eng = WeightedMetricEngine(np.r_[y, y], np.r_[p150c, p149])
        null_d = np.empty((N_PERM, 4))
        for st in range(0, N_PERM, BATCH_SIZE):
            en = min(st + BATCH_SIZE, N_PERM)
            sw = SWAPS[st:en, gi_oof].astype(float)
            null_d[st:en] = comb_eng(np.column_stack([1.0 - sw, sw])) - comb_eng(np.column_stack([sw, 1.0 - sw]))

        obs_d = pt150c - pt149
        p_raw = (1.0 + np.sum(np.abs(null_d) >= np.abs(obs_d)[None, :] - 1e-12, axis=0)) / (N_PERM + 1.0)

        # Probability max abs shift across common 149 pairs
        max_abs_p_shift = float(np.max(np.abs(p150c - p149)))
        mean_abs_p_shift = float(np.mean(np.abs(p150c - p149)))

        for j, met in enumerate(PROB_METRICS):
            rows.append({
                "Model": model, "Metric": met,
                "C149_Pooled": float(pt149[j]),
                "C150_on_Common149_Pooled": float(pt150c[j]),
                "C150_All150_Pooled": float(pt150a[j]),
                "Training_Effect_C150c_minus_C149": float(obs_d[j]),
                "Eval_Effect_C150a_minus_C150c": float(pt150a[j] - pt150c[j]),
                "Total_Effect_C150a_minus_C149": float(pt150a[j] - pt149[j]),
                "TrainEffect_CI95_Lo": float(np.quantile(b_diff[:, j], 0.025)),
                "TrainEffect_CI95_Hi": float(np.quantile(b_diff[:, j], 0.975)),
                "TrainEffect_Perm_P_Raw": float(p_raw[j]),
                "Mean_Abs_Prob_Shift": mean_abs_p_shift,
                "Max_Abs_Prob_Shift": max_abs_p_shift,
            })

        # Concordance
        q149 = pr149[pr149["Model"] == model].sort_values(["Repeat", "Pair_ID"])["Concordance"].to_numpy(float)
        q150c = pr150_c[pr150_c["Model"] == model].sort_values(["Repeat", "Pair_ID"])["Concordance"].to_numpy(float)
        q150a = pr150_all[pr150_all["Model"] == model].sort_values(["Repeat", "Pair_ID"])["Concordance"].to_numpy(float)
        c149_s = np.bincount(gi_pr, weights=q149, minlength=G)
        c150_s = np.bincount(gi_pr, weights=q150c, minlength=G)
        bd_c = (BW @ (c150_s - c149_s)) / b_pair_tot
        obs_dc = float(q150c.mean() - q149.mean())
        nd_c = (signs @ (c150_s - c149_s)) / len(q149)
        p_rc = float((1.0 + np.sum(np.abs(nd_c) >= abs(obs_dc) - 1e-12)) / (N_PERM + 1.0))

        rows.append({
            "Model": model, "Metric": "Within_Pair_Concordance",
            "C149_Pooled": float(q149.mean()),
            "C150_on_Common149_Pooled": float(q150c.mean()),
            "C150_All150_Pooled": float(q150a.mean()),
            "Training_Effect_C150c_minus_C149": obs_dc,
            "Eval_Effect_C150a_minus_C150c": float(q150a.mean() - q150c.mean()),
            "Total_Effect_C150a_minus_C149": float(q150a.mean() - q149.mean()),
            "TrainEffect_CI95_Lo": float(np.quantile(bd_c, 0.025)),
            "TrainEffect_CI95_Hi": float(np.quantile(bd_c, 0.975)),
            "TrainEffect_Perm_P_Raw": p_rc,
            "Mean_Abs_Prob_Shift": mean_abs_p_shift,
            "Max_Abs_Prob_Shift": max_abs_p_shift,
        })

    df_c = pd.DataFrame(rows)
    df_c["TrainEffect_Perm_P_Holm_35"] = holm_adjust(df_c["TrainEffect_Perm_P_Raw"].to_numpy())
    df_c["Sig_Holm_05"] = df_c["TrainEffect_Perm_P_Holm_35"] < 0.05
    return df_c


def fit_logistic_calibration(y, p, sample_weight=None):
    """Unregularized MLE for CITL (slope=1) and logistic recalibration (alpha, beta)."""
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    lp = logit(p_c)
    w = np.ones_like(y, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    w = w / np.sum(w)

    def nll_citl(a):
        z = np.clip(a[0] + lp, -30, 30)
        q = expit(z)
        return -np.sum(w * (y * np.log(np.clip(q, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-15, 1))))

    def nll_ab(ab):
        z = np.clip(ab[0] + ab[1] * lp, -30, 30)
        q = expit(z)
        return -np.sum(w * (y * np.log(np.clip(q, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-15, 1))))

    r_citl = minimize(nll_citl, [0.0], method="BFGS")
    r_ab = minimize(nll_ab, [0.0, 1.0], method="BFGS")
    return float(r_citl.x[0]), float(r_ab.x[0]), float(r_ab.x[1])


def calibration_bins(y, p, n_bins=10, strategy="quantile"):
    if strategy == "quantile":
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
        # Handle tied quantile edges cleanly via rank-based binning
        order = np.argsort(p, kind="stable")
        chunks = np.array_split(order, n_bins)
        rows = []
        ece = 0.0
        rmsce = 0.0
        mce = 0.0
        rel = 0.0
        res = 0.0
        y_bar = float(np.mean(y))
        N = len(y)
        for bi, idx in enumerate(chunks, 1):
            n_k = len(idx)
            mp = float(np.mean(p[idx]))
            obs = float(np.mean(y[idx]))
            gap = abs(obs - mp)
            ece += (n_k / N) * gap
            rmsce += (n_k / N) * (gap ** 2)
            mce = max(mce, gap)
            rel += (n_k / N) * ((mp - obs) ** 2)
            res += (n_k / N) * ((obs - y_bar) ** 2)
            rows.append({
                "Bin": bi, "Strategy": strategy, "N": n_k,
                "P_Min": float(p[idx].min()), "P_Max": float(p[idx].max()),
                "Mean_Predicted_Prob": mp, "Observed_Event_Rate": obs,
                "Abs_Gap": gap, "Signed_Gap_Obs_minus_Pred": obs - mp,
            })
        return pd.DataFrame(rows), ece, float(np.sqrt(rmsce)), mce, rel, res
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        rows = []
        ece = 0.0
        rmsce = 0.0
        mce = 0.0
        rel = 0.0
        res = 0.0
        y_bar = float(np.mean(y))
        N = len(y)
        for bi in range(n_bins):
            lo, hi = edges[bi], edges[bi + 1]
            mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
            n_k = int(np.sum(mask))
            if n_k == 0:
                rows.append({
                    "Bin": bi + 1, "Strategy": strategy, "N": 0,
                    "P_Min": lo, "P_Max": hi,
                    "Mean_Predicted_Prob": np.nan, "Observed_Event_Rate": np.nan,
                    "Abs_Gap": np.nan, "Signed_Gap_Obs_minus_Pred": np.nan,
                })
                continue
            mp = float(np.mean(p[mask]))
            obs = float(np.mean(y[mask]))
            gap = abs(obs - mp)
            ece += (n_k / N) * gap
            rmsce += (n_k / N) * (gap ** 2)
            mce = max(mce, gap)
            rel += (n_k / N) * ((mp - obs) ** 2)
            res += (n_k / N) * ((obs - y_bar) ** 2)
            rows.append({
                "Bin": bi + 1, "Strategy": strategy, "N": n_k,
                "P_Min": lo, "P_Max": hi,
                "Mean_Predicted_Prob": mp, "Observed_Event_Rate": obs,
                "Abs_Gap": gap, "Signed_Gap_Obs_minus_Pred": obs - mp,
            })
        return pd.DataFrame(rows), ece, float(np.sqrt(rmsce)), mce, rel, res


def compute_calibration_analysis(df_p7: pd.DataFrame):
    cal_rows = []
    bin_tables = []
    rng = np.random.default_rng(SEED + 202)
    N_CAL_BOOT = 2000  # Cluster bootstrap for CITL & calibration slope CIs

    for ds in ("C150",):
        sub_ds = df_p7[df_p7["Dataset"] == ds]
        for model in PRIMARY_7_MODELS:
            zm = sub_ds[sub_ds["Model"] == model].sort_values(["Repeat", "Pair_ID", "Actual"]).reset_index(drop=True)
            y = zm["Actual"].to_numpy(int)
            p = zm["Probability"].to_numpy(float)
            firms, gi = np.unique(zm["Canonical_Company_ID"].astype(str), return_inverse=True)
            G = len(firms)

            citl, alpha, slope = fit_logistic_calibration(y, p)
            b_q, ece_q, rmsce_q, mce_q, rel_q, res_q = calibration_bins(y, p, n_bins=10, strategy="quantile")
            b_u, ece_u, rmsce_u, mce_u, rel_u, res_u = calibration_bins(y, p, n_bins=10, strategy="uniform")
            b_q["Dataset"], b_q["Model"] = ds, model
            b_u["Dataset"], b_u["Model"] = ds, model
            bin_tables.extend([b_q, b_u])

            # Cluster bootstrap for CITL, slope, and ECE_Quantile
            bw = rng.multinomial(G, np.full(G, 1.0 / G), size=N_CAL_BOOT)
            citls, slopes = np.empty(N_CAL_BOOT), np.empty(N_CAL_BOOT)
            for bi in range(N_CAL_BOOT):
                w = bw[bi, gi].astype(float)
                c_b, _, s_b = fit_logistic_calibration(y, p, sample_weight=w)
                citls[bi] = c_b
                slopes[bi] = s_b

            brier = float(brier_score_loss(y, p))
            ll = float(log_loss(y, np.clip(p, EPS, 1.0 - EPS), labels=[0, 1]))
            y_bar = float(np.mean(y))
            unc = y_bar * (1.0 - y_bar)

            cal_rows.append({
                "Dataset": ds, "Model": model, "N_Predictions": len(y),
                "Observed_Prevalence": y_bar,
                "Mean_Predicted_Prob": float(np.mean(p)),
                "Mean_Prob_Bias": float(np.mean(p) - y_bar),
                "CITL_Intercept": citl,
                "CITL_CI95_Lo": float(np.quantile(citls, 0.025)),
                "CITL_CI95_Hi": float(np.quantile(citls, 0.975)),
                "Recal_Intercept_Alpha": alpha,
                "Calibration_Slope_Beta": slope,
                "Slope_CI95_Lo": float(np.quantile(slopes, 0.025)),
                "Slope_CI95_Hi": float(np.quantile(slopes, 0.975)),
                "ECE_Quantile_10": ece_q,
                "RMSCE_Quantile_10": rmsce_q,
                "MCE_Quantile_10": mce_q,
                "ECE_Uniform_10": ece_u,
                "RMSCE_Uniform_10": rmsce_u,
                "MCE_Uniform_10": mce_u,
                "Brier_Score": brier,
                "Log_Loss": ll,
                "Murphy_Reliability_10Q": rel_q,
                "Murphy_Resolution_10Q": res_q,
                "Murphy_Uncertainty": unc,
            })

    df_cal = pd.DataFrame(cal_rows)
    df_bins = pd.concat(bin_tables, ignore_index=True)

    with pd.ExcelWriter(OUT / "14_calibration_results.xlsx", engine="openpyxl") as writer:
        df_cal.to_excel(writer, sheet_name="Calibration_Summary", index=False)
        df_bins[df_bins["Strategy"] == "quantile"].to_excel(writer, sheet_name="Reliability_Bins_Quantile10", index=False)
        df_bins[df_bins["Strategy"] == "uniform"].to_excel(writer, sheet_name="Reliability_Bins_Uniform10", index=False)

    print("Saved 14_calibration_results.xlsx")
    print(df_cal[["Dataset", "Model", "CITL_Intercept", "Calibration_Slope_Beta", "ECE_Quantile_10", "ECE_Uniform_10", "Brier_Score", "Log_Loss"]].round(4).to_string(index=False))
    return df_cal, df_bins


def main():
    t0 = time.monotonic()
    df_oof = pd.read_csv(OUT / "09_complete_oof_predictions.csv", encoding="utf-8-sig")
    df149 = pd.read_csv(OUT / "03_matched_dataset_149_pairs.csv", encoding="utf-8-sig")
    df150 = pd.read_csv(OUT / "04_matched_dataset_150_pairs.csv", encoding="utf-8-sig")

    df_p7 = df_oof[df_oof["Suite"] == "Primary_7"].copy()

    # Section 8: Within-pair discrimination
    all_pairs, df_wp_sum = compute_within_pair_analysis(df_p7, df149, df150)

    # Section 9: Company-clustered statistical comparisons (10,000 boot + 10,000 perm + Holm)
    indiv149, paired149 = paired_cluster_inference_block(
        df_p7[df_p7["Dataset"] == "C149"], all_pairs[all_pairs["Dataset"] == "C149"], "C149"
    )
    indiv150, paired150 = paired_cluster_inference_block(
        df_p7[df_p7["Dataset"] == "C150"], all_pairs[all_pairs["Dataset"] == "C150"], "C150"
    )
    df_indiv = pd.concat([indiv149, indiv150], ignore_index=True)
    df_paired = pd.concat([paired149, paired150], ignore_index=True)
    df_c149_vs_c150 = compare_c149_vs_c150_common149(df_p7, all_pairs)

    # Also add combined 60-test Holm across both datasets for transparency? Better: clearly keep dataset-level families (24 prob, 6 conc, 30 all) in df_paired!
    with pd.ExcelWriter(OUT / "12_clustered_statistical_comparisons.xlsx", engine="openpyxl") as writer:
        df_indiv.to_excel(writer, sheet_name="Individual_Model_Cluster_CIs", index=False)
        df_paired[df_paired["Dataset"] == "C149"].to_excel(writer, sheet_name="C149_M18_vs_6_Refs", index=False)
        df_paired[df_paired["Dataset"] == "C150"].to_excel(writer, sheet_name="C150_M18_vs_6_Refs", index=False)
        df_c149_vs_c150.to_excel(writer, sheet_name="C150_vs_C149_Common149", index=False)

    print("Saved 12_clustered_statistical_comparisons.xlsx")
    print("\n=== C149 PAIRED COMPARISONS (M18 vs 6 REFS, 10k Boot + 10k Perm) ===")
    print(paired149[["Reference", "Metric", "Diff_M18_minus_Ref", "Unadj_CI95_Lo", "Unadj_CI95_Hi", "Perm_P_Raw", "Perm_P_Holm_Family", "Perm_P_Holm_All30"]].round(4).to_string(index=False))

    print("\n=== C150 vs C149 ON COMMON 149 PAIRS ===")
    print(df_c149_vs_c150[["Model", "Metric", "C149_Pooled", "C150_on_Common149_Pooled", "C150_All150_Pooled", "Training_Effect_C150c_minus_C149", "TrainEffect_Perm_P_Raw", "TrainEffect_Perm_P_Holm_35"]].round(4).to_string(index=False))

    # Section 10: Calibration analysis
    compute_calibration_analysis(df_p7)

    print(f"\nALL STATISTICAL, WITHIN-PAIR, AND CALIBRATION ANALYSES COMPLETED IN {(time.monotonic() - t0):.1f}s!")


if __name__ == "__main__":
    main()
