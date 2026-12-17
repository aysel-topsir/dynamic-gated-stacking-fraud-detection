"""
Runs both negative-control experiments (NC-1 invariant-5-feature pipeline sanity check; NC-2 within-pair randomized-label negative control, seed=2026) on locked 150-pair company-disjoint partitions.
"""
import os
"""
nc_02_run_negative_controls.py
Steps 2-4 of the Negative-Control Experiment on the 150 matched pairs (300 obs, 144 firms):
  1. NC1_Invariant5_ScalingVerified: All 7 models trained & evaluated ONLY on the 5
     theoretically & empirically invariant ratios (R04, R05, R06, R08, R09) using the
     scaling-verified 150-pair dataset and the exact locked company-disjoint outer/inner splits.
  2. NC1b_Invariant5_Unmodified: Sensitivity check using the unmodified C150 dataset's
     5 invariant ratios (confirming scaling correction does not alter negative-control outcome).
  3. NC2_WithinPairRandLabel_21Feats: All 7 models trained & evaluated on ALL 21 scaling-verified
     ratios after independently randomizing labels within each matched pair (seed=2026),
     preserving exact company-disjoint outer/inner splits and 50/50 within-firm balance.

Computes 10,000 company-cluster bootstrap 95% CIs and 10,000 company-cluster two-sided
tests against chance (0.500) for both Pooled ROC-AUC and Within-Pair Concordance.

Outputs saved strictly under outputs_negative_control/:
  - 04_negative_control_oof_predictions.csv
  - 05_negative_control_results_and_chance_tests.xlsx
  - nc_randomized_label_assignment.csv
"""
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("FRAUDLENS_ROOT", Path(__file__).resolve().parents[2]))
OUT_MATCH = BASE / "outputs_matched_final_149_150"
OUT_NC = BASE / "outputs_negative_control"
WEIGHT = BASE / "tabpfn-v3.5-20260909.safetensors"

SEED = 21
RAND_LABEL_SEED = 2026
EPS = 1e-8
MIN_RECALL = 0.60
MAX_FPR = 0.25
N_BOOT = 10000
N_PERM = 10000
BATCH_SIZE = 250

BASES = ["TabPFN", "XGBoost", "RF", "Bagging"]
PRIMARY_7 = ["TabPFN", "XGBoost", "Random_Forest", "Bagging", "Equal_Voting", "Static_Weighted", "M18_Hybrid"]
FEATS_21 = [
    "TY/TÖ", "NFB/TÖ", "TKVY/TÖ", "T.DÖN.V/ TKVY", "T.DÖN.V-Stok/ TKVY",
    "NAKİT/ TKVY", "DK(Z)/ TÖ", "İTTA/TA", "İTTB/TB", "MDV/TÖ",
    "SFVÖK-EFK/MDV", "SFVÖK-EFK/TV", "DK(Z)/MDV", "EFK/H", "EFDG/H",
    "SFVÖK/EFK", "EFK/TV", "DK(Z)/TK", "NetDönKarı*/MDV*", "SFDK(Z)/TÖ",
    "FAVÖK/T.DuranV",
]
NC_5 = ["T.DÖN.V/ TKVY", "T.DÖN.V-Stok/ TKVY", "NAKİT/ TKVY", "İTTA/TA", "İTTB/TB"]

GRID = np.unique(np.round(np.r_[np.arange(0.25, 0.601, 0.005), 0.333], 3))
CANDIDATES = [
    {"Alpha": float(a), "Reg": float(r), "Intercept": 0.002, "K": int(k), "Corr": 0.90, "FN_Cost": 1.0}
    for a, r, k in itertools.product([0.0, 0.20, 0.40, 0.60, 0.80], [0.03, 0.10], [0, 7, 14])
]
STATIC_CFG = {"Alpha": 0.0, "Reg": 0.03, "Intercept": 0.002, "K": 0, "Corr": 0.90, "FN_Cost": 1.0}


def make_base(name):
    if name == "TabPFN":
        est = TabPFNClassifier(device="cuda", model_path=str(WEIGHT), n_estimators=2, random_state=SEED)
    elif name == "XGBoost":
        est = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03, min_child_weight=3,
            subsample=0.90, colsample_bytree=0.90, gamma=0.10,
            objective="binary:logistic", eval_metric="logloss", random_state=SEED, n_jobs=1, verbosity=0,
        )
    elif name == "RF":
        est = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=1)
    elif name == "Bagging":
        est = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED), n_estimators=25, random_state=SEED, n_jobs=1)
    else:
        raise ValueError(name)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def base_matrix(X, y, g, tr, te, seed):
    assert set(g[tr]).isdisjoint(g[te])
    cv = list(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed).split(X[tr], y[tr], g[tr]))
    A = np.full((len(tr), 4), np.nan)
    B = np.full((len(te), 4), np.nan)
    for j, bname in enumerate(BASES):
        for a, b in cv:
            assert set(g[tr[a]]).isdisjoint(g[tr[b]])
            m = make_base(bname).fit(X[tr[a]], y[tr[a]])
            A[b, j] = np.clip(m.predict_proba(X[tr[b]])[:, 1], EPS, 1.0 - EPS)
        mf = make_base(bname).fit(X[tr], y[tr])
        B[:, j] = np.clip(mf.predict_proba(X[te])[:, 1], EPS, 1.0 - EPS)
    assert np.isfinite(A).all() and np.isfinite(B).all()
    return A, B


def select_features(XX, yy, k, corr_thr=0.90):
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.nan_to_num(np.corrcoef(XX.T, yy))
    rel = np.abs(corr[:-1, -1])
    red = np.abs(corr[:-1, :-1])
    sel = []
    for j in np.argsort(-rel, kind="stable"):
        if np.std(XX[:, j]) == 0:
            continue
        if all(red[j, s] <= corr_thr for s in sel):
            sel.append(int(j))
        if len(sel) >= k:
            break
    return np.asarray(sel, dtype=int)


def predict_gate(X, y, A, B, tr, te, c, static=False):
    c = dict(c)
    alpha = c["Alpha"]
    n, m = A.shape

    def meta_p(P):
        return np.column_stack([P, np.abs(P - 0.5), P.std(axis=1), P.max(axis=1) - P.min(axis=1), P.mean(axis=1)])

    ZA, ZB = meta_p(A), meta_p(B)
    if c["K"] > 0 and not static:
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_i = np.where(np.isnan(X[tr]), med, X[tr])
        Xte_i = np.where(np.isnan(X[te]), med, X[te])
        idx = select_features(Xtr_i, y[tr], c["K"], c["Corr"])
        if len(idx) > 0:
            ZA = np.column_stack([ZA, Xtr_i[:, idx]])
            ZB = np.column_stack([ZB, Xte_i[:, idx]])

    if static:
        U = np.ones((n, 1))
        V = np.ones((len(te), 1))
    else:
        sc = StandardScaler()
        ZA = np.clip(sc.fit_transform(ZA), -5, 5)
        ZB = np.clip(sc.transform(ZB), -5, 5)
        U = np.column_stack([np.ones(n), ZA])
        V = np.column_stack([np.ones(len(te)), ZB])

    d = U.shape[1]
    pen = np.full((d, m), c["Reg"])
    pen[0, :] = c["Intercept"]
    yt = y[tr]

    def obj(theta):
        W = theta.reshape(d, m)
        w = softmax(U @ W, axis=1)
        q = np.sum(w * A, axis=1)
        p = np.clip(alpha * A[:, 0] + (1.0 - alpha) * q, EPS, 1.0 - EPS)
        loss = -np.mean(yt * np.log(p) + (1.0 - yt) * np.log1p(-p)) + 0.5 * np.sum(pen * W ** 2)
        dp = ((p - yt) / (p * (1.0 - p))) / n
        dlog = (1.0 - alpha) * dp[:, None] * w * (A - q[:, None])
        grad = U.T @ dlog + pen * W
        return float(loss), grad.ravel()

    res = minimize(obj, np.zeros(d * m), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
    w_te = (1.0 - alpha) * softmax(V @ res.x.reshape(d, m), axis=1)
    w_te[:, 0] += alpha
    p_te = np.clip(np.sum(w_te * B, axis=1), EPS, 1.0 - EPS)
    return p_te, bool(res.success)


def choose_thresholds(yt, p):
    pred = p[:, None] >= GRID[None, :]
    pos = yt[:, None] == 1
    tp = np.sum(pred & pos, axis=0).astype(float)
    fp = np.sum(pred & (~pos), axis=0).astype(float)
    fn = np.sum(yt == 1) - tp
    tn = np.sum(yt == 0) - fp
    rec = tp / np.maximum(tp + fn, 1.0)
    fpr = fp / np.maximum(fp + tn, 1.0)
    f1 = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0)
    acc = (tp + tn) / len(yt)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, den, out=np.zeros_like(tp), where=den > 0)
    viol = np.maximum(MIN_RECALL - rec, 0.0) + np.maximum(fpr - MAX_FPR, 0.0)
    z = pd.DataFrame({
        "Threshold": GRID, "Accuracy": acc, "Recall": rec, "FPR": fpr,
        "F1": f1, "MCC": mcc, "Violation": viol, "Distance_050": np.abs(GRID - 0.5),
    })

    def top(fr, cols, asc):
        return fr.sort_values(cols, ascending=asc, kind="stable").iloc[0]

    a = top(z, ["Accuracy", "F1", "Distance_050"], [False, False, True])
    ff = z[z.FPR <= MAX_FPR]
    e = top(ff, ["Recall", "F1", "FPR"], [False, False, True]) if len(ff) else top(z, ["FPR", "Recall", "F1"], [True, False, False])
    feas = z[(z.Recall >= MIN_RECALL) & (z.FPR <= MAX_FPR)]
    bal = top(feas, ["MCC", "F1", "Accuracy", "Distance_050"], [False, False, False, True]) if len(feas) else top(z, ["Violation", "MCC", "F1", "Accuracy"], [True, False, False, False])

    thrs = {
        "Fixed_0.500": 0.500, "Inner_Accuracy": float(a.Threshold),
        "Inner_FPR25": float(e.Threshold), "Inner_Balanced": float(bal.Threshold),
    }
    sc = {
        "Balanced_Feasible": bool(len(feas)), "Balanced_Violation": float(bal.Violation),
        "Balanced_MCC": float(bal.MCC), "Balanced_F1": float(bal.F1),
        "AP": float(average_precision_score(yt, p)), "Brier": float(brier_score_loss(yt, p)),
    }
    return thrs, sc


def run_nc_suite(exp_label, df, feat_cols, y_override, df_sp_c150):
    print(f"\n{'='*78}\nRUNNING {exp_label} | N={len(df)}, P={len(feat_cols)}\n{'='*78}", flush=True)
    X = df[feat_cols].to_numpy(float)
    y = y_override.astype(int)
    g = df["Canonical_Company_ID"].to_numpy()

    oof_rows = []
    for rep in (1, 2):
        for fld in range(1, 6):
            t0 = time.monotonic()
            fsp = df_sp_c150[(df_sp_c150["Repeat"] == rep) & (df_sp_c150["Fold"] == fld)]
            tr = np.sort(fsp[fsp["Partition"] == "Train"]["Row_ID"].to_numpy(int))
            te = np.sort(fsp[fsp["Partition"] == "Test"]["Row_ID"].to_numpy(int))
            assert set(g[tr]).isdisjoint(g[te])

            # Preserve exact inner split seed rule 50000 + rep*100 + fld (using true Class for split parity,
            # which is identical to y because within-pair randomization keeps exact 50/50 balance per firm!)
            in_cv = list(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=50000 + rep * 100 + fld).split(X[tr], df["Class"].to_numpy(int)[tr], g[tr]))
            parts = []
            for k, (ia, ib) in enumerate(in_cv):
                Ai, Bi = base_matrix(X, y, g, tr[ia], tr[ib], 91000 + k)
                parts.append({"A": Ai, "B": Bi, "tr": tr[ia], "va": tr[ib], "pos": ib})

            Ao, Bo = base_matrix(X, y, g, tr, te, 92000 + rep * 100 + fld)
            yt = y[tr]

            # Inner M18 candidate selection
            trials, tpreds = [], {}
            for ci, c in enumerate(CANDIDATES):
                pin = np.full(len(tr), np.nan)
                ok = True
                for z in parts:
                    q, s = predict_gate(X, y, z["A"], z["B"], z["tr"], z["va"], c)
                    pin[z["pos"]] = q
                    ok = ok and s
                _, sc = choose_thresholds(yt, pin)
                trials.append({"Idx": ci, "Success": ok, **sc})
                tpreds[ci] = pin
            dft = pd.DataFrame(trials)
            val = dft[dft["Success"]]
            if len(val) == 0:
                val = dft
            best_i = int(val.sort_values(
                ["Balanced_Feasible", "Balanced_Violation", "Balanced_MCC", "Balanced_F1", "AP", "Brier"],
                ascending=[False, True, False, False, False, True],
                kind="stable",
            ).iloc[0]["Idx"])
            best_cfg = CANDIDATES[best_i]

            in_stat = np.full(len(tr), np.nan)
            for z in parts:
                in_stat[z["pos"]], _ = predict_gate(X, y, z["A"], z["B"], z["tr"], z["va"], STATIC_CFG, static=True)

            in_d = {
                "TabPFN": np.full(len(tr), np.nan), "XGBoost": np.full(len(tr), np.nan),
                "Random_Forest": np.full(len(tr), np.nan), "Bagging": np.full(len(tr), np.nan),
                "Equal_Voting": np.full(len(tr), np.nan), "Static_Weighted": in_stat, "M18_Hybrid": tpreds[best_i],
            }
            for z in parts:
                pos = z["pos"]
                in_d["TabPFN"][pos], in_d["XGBoost"][pos], in_d["Random_Forest"][pos], in_d["Bagging"][pos] = z["B"][:, 0], z["B"][:, 1], z["B"][:, 2], z["B"][:, 3]
                in_d["Equal_Voting"][pos] = z["B"].mean(axis=1)

            p_m18, _ = predict_gate(X, y, Ao, Bo, tr, te, best_cfg)
            p_stat, _ = predict_gate(X, y, Ao, Bo, tr, te, STATIC_CFG, static=True)
            out_d = {
                "TabPFN": Bo[:, 0], "XGBoost": Bo[:, 1], "Random_Forest": Bo[:, 2], "Bagging": Bo[:, 3],
                "Equal_Voting": Bo.mean(axis=1), "Static_Weighted": p_stat, "M18_Hybrid": p_m18,
            }

            for mname, p_te in out_d.items():
                thrs, _ = choose_thresholds(yt, in_d[mname])
                for i_r, r_idx in enumerate(te):
                    rm = df.iloc[r_idx]
                    oof_rows.append({
                        "Experiment": exp_label, "Model": mname, "Repeat": rep, "Fold": fld,
                        "Row_ID": int(r_idx), "Pair_ID": rm["Pair_ID"],
                        "Canonical_Company_ID": rm["Canonical_Company_ID"],
                        "Company_Name": rm["Company_Name"],
                        "True_Class": int(rm["Class"]),
                        "Eval_Label": int(y[r_idx]),
                        "Probability": float(p_te[i_r]),
                        **{f"Thr_{k}": float(v) for k, v in thrs.items()},
                    })
            print(f"  {exp_label} R{rep}_F{fld} | M18 AUC={roc_auc_score(y[te], p_m18):.4f} | TabPFN AUC={roc_auc_score(y[te], Bo[:, 0]):.4f} | {time.monotonic()-t0:.1f}s", flush=True)

    return pd.DataFrame(oof_rows)


class WeightedROCEngine:
    def __init__(self, y, p):
        self.y = np.asarray(y, dtype=int)
        self.p = np.asarray(p, dtype=float)
        self.order = np.argsort(-self.p, kind="stable")
        sp = self.p[self.order]
        self.starts = np.r_[0, np.flatnonzero(sp[1:] != sp[:-1]) + 1]
        self.sy = self.y[self.order]

    def auc(self, W):
        W = np.atleast_2d(W).astype(float)
        sw = W[:, self.order]
        pw = np.add.reduceat(sw * self.sy, self.starts, axis=1)
        nw = np.add.reduceat(sw * (1 - self.sy), self.starts, axis=1)
        cp = np.cumsum(pw, axis=1)
        cn = np.cumsum(nw, axis=1)
        tpr = cp / pw.sum(axis=1, keepdims=True)
        fpr = cn / nw.sum(axis=1, keepdims=True)
        tpr_e = np.concatenate([np.zeros((len(W), 1)), tpr], axis=1)
        fpr_e = np.concatenate([np.zeros((len(W), 1)), fpr], axis=1)
        return np.sum(0.5 * (tpr_e[:, 1:] + tpr_e[:, :-1]) * (fpr_e[:, 1:] - fpr_e[:, :-1]), axis=1)


def compute_clustered_stats_and_chance_tests(df_oof):
    """Compute pooled & fold-mean metrics, 10k company-cluster 95% CIs, and 10k tests vs 0.500."""
    rng = np.random.default_rng(SEED)
    sum_rows = []
    pair_rows_all = []

    for exp_label in df_oof["Experiment"].unique():
        sub_e = df_oof[df_oof["Experiment"] == exp_label]
        ref_m = sub_e[sub_e["Model"] == "M18_Hybrid"].sort_values(["Repeat", "Pair_ID", "Eval_Label"]).reset_index(drop=True)
        firms, gi = np.unique(ref_m["Canonical_Company_ID"].astype(str), return_inverse=True)
        G = len(firms)
        assert G == 144

        BW = rng.multinomial(G, np.full(G, 1.0 / G), size=N_BOOT)
        FLIPS = rng.integers(0, 2, size=(N_PERM, G), dtype=np.int8)
        SIGNS = 2.0 * FLIPS.astype(float) - 1.0

        for model in PRIMARY_7:
            zm = sub_e[sub_e["Model"] == model].sort_values(["Repeat", "Pair_ID", "Eval_Label"]).reset_index(drop=True)
            y = zm["Eval_Label"].to_numpy(int)
            p = zm["Probability"].to_numpy(float)

            # Pooled probability metrics
            p_auc = float(roc_auc_score(y, p))
            p_ap = float(average_precision_score(y, p))
            p_br = float(brier_score_loss(y, p))
            p_ll = float(log_loss(y, np.clip(p, EPS, 1.0 - EPS), labels=[0, 1]))
            p_acc50 = float(accuracy_score(y, (p >= 0.5).astype(int)))
            p_acc_in = float(accuracy_score(y, (p >= zm["Thr_Inner_Accuracy"].to_numpy(float)).astype(int)))

            # Fold-mean ROC-AUC
            f_aucs = [roc_auc_score(fg["Eval_Label"], fg["Probability"]) for _, fg in zm.groupby(["Repeat", "Fold"])]

            # 10,000 company-cluster bootstrap for Pooled ROC-AUC
            eng = WeightedROCEngine(y, p)
            b_aucs = np.empty(N_BOOT)
            for st in range(0, N_BOOT, BATCH_SIZE):
                en = min(st + BATCH_SIZE, N_BOOT)
                b_aucs[st:en] = eng.auc(BW[st:en, gi])

            # 10,000 company-cluster within-firm label-flip permutation test vs H0: ROC-AUC = 0.500
            # Flipping labels y -> 1-y for a firm g is equivalent to swapping positive/negative roles of firm g!
            # Using combined [y, 1-y] vector with score [p, p], selecting y if flip==0 else 1-y:
            comb_y = np.r_[y, 1 - y]
            comb_p = np.r_[p, p]
            comb_eng = WeightedROCEngine(comb_y, comb_p)
            null_aucs = np.empty(N_PERM)
            for st in range(0, N_PERM, BATCH_SIZE):
                en = min(st + N_PERM, st + BATCH_SIZE)
                en = min(st + BATCH_SIZE, N_PERM)
                fl = FLIPS[st:en, gi].astype(float)
                W_null = np.column_stack([1.0 - fl, fl])
                null_aucs[st:en] = comb_eng.auc(W_null)
            p_auc_vs_chance = float((1.0 + np.sum(np.abs(null_aucs - 0.5) >= abs(p_auc - 0.5) - 1e-12)) / (N_PERM + 1.0))

            # Within-pair concordance (Eval_Label == 1 minus Eval_Label == 0)
            p0 = zm[zm["Eval_Label"] == 0][["Repeat", "Pair_ID", "Canonical_Company_ID", "Probability"]].rename(columns={"Probability": "P_Label0"})
            p1 = zm[zm["Eval_Label"] == 1][["Repeat", "Pair_ID", "Canonical_Company_ID", "Probability"]].rename(columns={"Probability": "P_Label1"})
            pr = p0.merge(p1, on=["Repeat", "Pair_ID", "Canonical_Company_ID"], validate="one_to_one").sort_values(["Repeat", "Pair_ID"]).reset_index(drop=True)
            pr["Delta_P"] = pr["P_Label1"] - pr["P_Label0"]
            pr["Is_Pos"] = (pr["Delta_P"] > 1e-12).astype(float)
            pr["Is_Tie"] = (np.abs(pr["Delta_P"]) <= 1e-12).astype(float)
            pr["Is_Neg"] = (pr["Delta_P"] < -1e-12).astype(float)
            pr["Concordance"] = pr["Is_Pos"] + 0.5 * pr["Is_Tie"]
            pr["Experiment"] = exp_label
            pr["Model"] = model
            pair_rows_all.append(pr)

            firm_to_i = {f: i for i, f in enumerate(firms)}
            gi_pr = np.array([firm_to_i[str(f)] for f in pr["Canonical_Company_ID"]], dtype=int)
            conc_v = pr["Concordance"].to_numpy(float)
            dp_v = pr["Delta_P"].to_numpy(float)

            for wt_lbl, obs_w in [
                ("Unweighted_150Pairs", np.ones(len(pr))),
                ("EqualCompanyPeriod_Weighted", np.where(pr["Pair_ID"].isin(["COMP_041", "COMP_042"]), 0.5, 1.0)),
            ]:
                tw = obs_w.sum()
                conc_pt = float(np.sum(obs_w * conc_v) / tw)
                mean_dp = float(np.sum(obs_w * dp_v) / tw)
                med_dp = float(np.median(dp_v))

                # 10,000 company-cluster bootstrap CI for concordance
                cw = np.bincount(gi_pr, weights=obs_w, minlength=G)
                cc = np.bincount(gi_pr, weights=obs_w * conc_v, minlength=G)
                b_conc = (BW @ cc) / (BW @ cw)

                # Exact two-sided company-cluster sign-flip test vs H0: Concordance = 0.500
                c_centered = np.bincount(gi_pr, weights=obs_w * (conc_v - 0.5), minlength=G)
                null_c = (SIGNS @ c_centered) / tw
                p_conc_vs_chance = float((1.0 + np.sum(np.abs(null_c) >= abs(conc_pt - 0.5) - 1e-12)) / (N_PERM + 1.0))

                auc_ci_lo, auc_ci_hi = float(np.quantile(b_aucs, 0.025)), float(np.quantile(b_aucs, 0.975))
                c_ci_lo, c_ci_hi = float(np.quantile(b_conc, 0.025)), float(np.quantile(b_conc, 0.975))

                sum_rows.append({
                    "Experiment": exp_label,
                    "Weighting": wt_lbl,
                    "Model": model,
                    "N_Pooled_OOF": len(y),
                    "N_Pair_Evals": len(pr),
                    "N_Company_Clusters": G,
                    "FoldMean_ROC_AUC": float(np.mean(f_aucs)),
                    "Pooled_ROC_AUC": p_auc,
                    "ROC_AUC_CI95_Lo": auc_ci_lo,
                    "ROC_AUC_CI95_Hi": auc_ci_hi,
                    "ROC_AUC_CI_Includes_050": (auc_ci_lo <= 0.5 <= auc_ci_hi),
                    "ROC_AUC_P_vs_Chance_050": p_auc_vs_chance,
                    "Pooled_AP": p_ap,
                    "Pooled_Brier": p_br,
                    "Pooled_LogLoss": p_ll,
                    "Pooled_Acc_Fixed050": p_acc50,
                    "Pooled_Acc_InnerAcc": p_acc_in,
                    "Pct_DeltaP_Pos": 100.0 * float(np.sum(obs_w * pr["Is_Pos"]) / tw),
                    "Pct_Ties": 100.0 * float(np.sum(obs_w * pr["Is_Tie"]) / tw),
                    "Pct_DeltaP_Neg": 100.0 * float(np.sum(obs_w * pr["Is_Neg"]) / tw),
                    "Within_Pair_Concordance": conc_pt,
                    "Concordance_CI95_Lo": c_ci_lo,
                    "Concordance_CI95_Hi": c_ci_hi,
                    "Concordance_CI_Includes_050": (c_ci_lo <= 0.5 <= c_ci_hi),
                    "Concordance_P_vs_Chance_050": p_conc_vs_chance,
                    "Mean_DeltaP": mean_dp,
                    "Median_DeltaP": med_dp,
                    "Max_Abs_DeltaP": float(np.max(np.abs(dp_v))),
                })

    return pd.DataFrame(sum_rows), pd.concat(pair_rows_all, ignore_index=True)


def main():
    t0 = time.monotonic()
    df_sv = pd.read_csv(OUT_NC / "03_scaling_verified_dataset_150_pairs.csv", encoding="utf-8-sig")
    df_raw = pd.read_csv(OUT_MATCH / "04_matched_dataset_150_pairs.csv", encoding="utf-8-sig")
    df_sp = pd.read_csv(OUT_MATCH / "07_validation_partitions.csv", encoding="utf-8-sig")
    df_sp_c150 = df_sp[df_sp["Dataset"] == "C150"].copy()

    # Build deterministic within-pair randomized labels (seed = 2026)
    rng_lbl = np.random.default_rng(RAND_LABEL_SEED)
    uniq_pairs = sorted(df_sv["Pair_ID"].unique())
    flip_map = {pid: int(rng_lbl.integers(0, 2)) for pid in uniq_pairs}
    y_true = df_sv["Class"].to_numpy(int)
    y_rand = np.array([1 - y_true[i] if flip_map[df_sv.iloc[i]["Pair_ID"]] == 1 else y_true[i] for i in range(len(df_sv))], dtype=int)
    n_flipped = sum(flip_map.values())
    print(f"Within-pair randomized label control (seed={RAND_LABEL_SEED}): flipped {n_flipped}/150 pairs ({100*n_flipped/150:.1f}%), class counts={np.bincount(y_rand).tolist()}")

    # Save exact randomized label assignment for complete auditability
    lbl_df = df_sv[["Row_ID", "Pair_ID", "Canonical_Company_ID", "Company_Name", "Statement_Status", "Class"]].copy()
    lbl_df["Pair_Flipped"] = lbl_df["Pair_ID"].map(flip_map).astype(bool)
    lbl_df["Randomized_Label"] = y_rand
    lbl_df.to_csv(OUT_NC / "nc_randomized_label_assignment.csv", index=False, encoding="utf-8-sig")

    # Run all 3 negative-control suites
    oof_nc1 = run_nc_suite("NC1_Invariant5_ScalingVerified", df_sv, NC_5, y_true, df_sp_c150)
    oof_nc1b = run_nc_suite("NC1b_Invariant5_UnmodifiedRaw", df_raw, NC_5, y_true, df_sp_c150)
    oof_nc2 = run_nc_suite("NC2_WithinPairRandLabel_21Feats", df_sv, FEATS_21, y_rand, df_sp_c150)

    df_oof = pd.concat([oof_nc1, oof_nc1b, oof_nc2], ignore_index=True)
    df_oof.to_csv(OUT_NC / "04_negative_control_oof_predictions.csv", index=False, encoding="utf-8-sig")

    df_res, df_pairs = compute_clustered_stats_and_chance_tests(df_oof)

    # Load real C150 benchmark (from existing outputs_matched_final_149_150) for reference comparison sheet
    real_ci = pd.read_excel(OUT_MATCH / "12_clustered_statistical_comparisons.xlsx", sheet_name="Individual_Model_Cluster_CIs")
    real_c150 = real_ci[(real_ci["Dataset"] == "C150") & (real_ci["Metric"].isin(["ROC_AUC", "Within_Pair_Concordance"]))].copy()

    with pd.ExcelWriter(OUT_NC / "05_negative_control_results_and_chance_tests.xlsx", engine="openpyxl") as writer:
        df_res[df_res["Weighting"] == "Unweighted_150Pairs"].to_excel(writer, sheet_name="Summary_Unweighted_150Pairs", index=False)
        df_res[df_res["Weighting"] == "EqualCompanyPeriod_Weighted"].to_excel(writer, sheet_name="Summary_EqCP_Weighted", index=False)
        real_c150.to_excel(writer, sheet_name="Real_C150_Benchmark_Ref", index=False)
        df_pairs.to_excel(writer, sheet_name="All_Pair_Level_DeltaP", index=False)

    print(f"\nCOMPLETED ALL NEGATIVE-CONTROL EXPERIMENTS & 10K CHANCE TESTS IN {(time.monotonic()-t0)/60:.2f} min!")
    view = df_res[df_res["Weighting"] == "Unweighted_150Pairs"][[
        "Experiment", "Model", "Pooled_ROC_AUC", "ROC_AUC_CI95_Lo", "ROC_AUC_CI95_Hi", "ROC_AUC_P_vs_Chance_050",
        "Within_Pair_Concordance", "Concordance_CI95_Lo", "Concordance_CI95_Hi", "Concordance_P_vs_Chance_050",
        "Pct_Ties", "Max_Abs_DeltaP",
    ]]
    print(view.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
