"""
Runs the strict two-level nested duplicate-aware 5x2 grouped CV for all 7 models and fixed/optimized ablations (requires TabPFN v3.5 checkpoint).
"""
"""
03_run_nested_m18_experiments.py
Steps 5 & 7: Executes the authoritative strict-nested Experiment 32/34 M18 Dynamic Gated
Stacking pipeline on BOTH C149 (149 pairs, 298 obs) and C150 (150 pairs, 300 obs).

Outputs produced:
  - 09_complete_oof_predictions.csv (all outer-test predictions from BOTH repetitions,
    all 7 primary models + all fixed-config & independently-optimized ablation variants,
    for both C149 and C150)
  - 10_model_performance_149_vs_150.xlsx (fold-mean and pooled metrics for all 7 models,
    all policies, C149 vs C150 vs C150-on-Common-149 vs Primary Exp 32 benchmark, plus timings)
  - 13_ablation_results.xlsx (Fixed-configuration ablation matching Exp 34 AND Independently
    optimized ablation for both C149 and C150, fold-mean and pooled metrics + paired deltas)
  - reproducibility_package/selected_configs_and_thresholds.csv
  - reproducibility_package/dynamic_gate_weights.csv
"""
import itertools
import json
import os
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
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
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
OUT = BASE / "outputs_matched_final_149_150"
CACHE_ROOT = OUT / "cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
WEIGHT = BASE / "tabpfn-v3.5-20260909.safetensors"
ADV = BASE / "advisor_results"

SEED = 21
EPS = 1e-8
MIN_RECALL = 0.60
MAX_FPR = 0.25
DEVICE = "cpu"
BASES = ["TabPFN", "XGBoost", "RF", "Bagging"]

FEATS_21_NAMES = [
    "TY/TÖ", "NFB/TÖ", "TKVY/TÖ", "T.DÖN.V/ TKVY", "T.DÖN.V-Stok/ TKVY",
    "NAKİT/ TKVY", "DK(Z)/ TÖ", "İTTA/TA", "İTTB/TB", "MDV/TÖ",
    "SFVÖK-EFK/MDV", "SFVÖK-EFK/TV", "DK(Z)/MDV", "EFK/H", "EFDG/H",
    "SFVÖK/EFK", "EFK/TV", "DK(Z)/TK", "NetDönKarı*/MDV*", "SFDK(Z)/TÖ",
    "FAVÖK/T.DuranV",
]

GRID = np.unique(np.round(np.r_[np.arange(0.25, 0.601, 0.005), 0.333], 3))
CANDIDATES = [
    dict(Alpha=float(a), Reg=float(r), Intercept=0.002, K=int(k), Corr=0.90, FN_Cost=1.0)
    for a, r, k in itertools.product([0.0, 0.20, 0.40, 0.60, 0.80], [0.03, 0.10], [0, 7, 14])
]
assert len(CANDIDATES) == 30

STATIC_CONFIG_EXP32 = dict(Alpha=0.0, Reg=0.03, Intercept=0.002, K=0, Corr=0.90, FN_Cost=1.0)

PRIMARY_7_MODELS = [
    "TabPFN",
    "XGBoost",
    "Random_Forest",
    "Bagging",
    "Equal_Voting",
    "Static_Weighted",
    "M18_Hybrid",
]

# Exact Experiment 34 ablation variants: (drop_idx, static, force_K0, force_Alpha0)
ABLATION_VARIANTS = {
    "M18_Hybrid": (None, False, False, False),
    "Without_Meta_FS": (None, False, True, False),
    "Without_TabPFN": (0, False, False, True),
    "Without_XGBoost": (1, False, False, False),
    "Without_RF": (2, False, False, False),
    "Without_BT": (3, False, False, False),
    "Without_Weight_Constraint": (None, False, False, True),
    "Static_Weighted_FixedAlpha": (None, True, True, False),
    "Static_Weighted_Unconstrained": (None, True, True, True),
}

REPORT_POLICIES = [
    "Fixed_0.500",
    "Fixed_0.333",
    "Inner_Accuracy",
    "Inner_FPR25",
    "Inner_Balanced",
    "Inner_F1",
    "Inner_MCC",
    "Inner_F2",
    "Inner_Cost",
]


def make_base(name: str):
    if name == "TabPFN":
        est = TabPFNClassifier(device=DEVICE, model_path=str(WEIGHT), n_estimators=2, random_state=SEED)
    elif name == "XGBoost":
        est = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03, min_child_weight=3,
            subsample=0.90, colsample_bytree=0.90, gamma=0.10,
            objective="binary:logistic", eval_metric="logloss",
            random_state=SEED, n_jobs=1, verbosity=0,
        )
    elif name == "RF":
        est = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=1)
    elif name == "Bagging":
        est = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED),
            n_estimators=25, random_state=SEED, n_jobs=1,
        )
    else:
        raise ValueError(name)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def audit_split(tr, te, y, groups, pair_ids):
    assert len(np.intersect1d(tr, te)) == 0
    assert set(groups[tr]).isdisjoint(groups[te])
    assert set(pair_ids[tr]).isdisjoint(pair_ids[te])
    assert len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2


def group_splits(ids, X, y, groups, pair_ids, seed, n_splits=2):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    res = list(cv.split(X[ids], y[ids], groups[ids]))
    for a, b in res:
        audit_split(ids[a], ids[b], y, groups, pair_ids)
    assert np.array_equal(np.sort(np.concatenate([b for _, b in res])), np.arange(len(ids)))
    return res


def base_predict(name, X, y, groups, pair_ids, tr, te):
    audit_split(tr, te, y, groups, pair_ids)
    t0 = time.monotonic()
    mdl = make_base(name)
    mdl.fit(X[tr], y[tr])
    p = mdl.predict_proba(X[te])[:, 1]
    dt = time.monotonic() - t0
    return np.clip(p, EPS, 1.0 - EPS), dt


def get_base_matrix(ds_name, X, y, groups, pair_ids, tr, te, seed, tag):
    audit_split(tr, te, y, groups, pair_ids)
    cdir = CACHE_ROOT / ds_name
    cdir.mkdir(parents=True, exist_ok=True)
    path = cdir / f"{tag}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if (
                int(z["seed"].item()) == seed
                and np.array_equal(z["train"], tr)
                and np.array_equal(z["test"], te)
            ):
                return z["A"].copy(), z["B"].copy(), json.loads(str(z["timings"].item()))

    cv = group_splits(tr, X, y, groups, pair_ids, seed, n_splits=2)
    A = np.full((len(tr), len(BASES)), np.nan)
    B = np.full((len(te), len(BASES)), np.nan)
    timings = {}
    for j, bname in enumerate(BASES):
        dt_sub = 0.0
        for a, b in cv:
            A[b, j], dt1 = base_predict(bname, X, y, groups, pair_ids, tr[a], tr[b])
            dt_sub += dt1
        B[:, j], dt_full = base_predict(bname, X, y, groups, pair_ids, tr, te)
        timings[bname] = {"oof_sec": dt_sub, "full_sec": dt_full}

    assert np.isfinite(A).all() and np.isfinite(B).all()
    assert np.all((A >= EPS) & (A <= 1.0 - EPS)) and np.all((B >= EPS) & (B <= 1.0 - EPS))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, seed=seed, train=tr, test=te, A=A, B=B, timings=json.dumps(timings))
    os.replace(tmp, path)
    return A, B, timings


def select_features(XX, yy, k, corr_threshold=0.90):
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(XX.T, yy)
    corr = np.nan_to_num(corr)
    relevance = np.abs(corr[:-1, -1])
    redundancy = np.abs(corr[:-1, :-1])
    order = np.argsort(-relevance, kind="stable")
    selected = []
    for j in order:
        if np.std(XX[:, j]) == 0:
            continue
        if all(redundancy[j, s] <= corr_threshold for s in selected):
            selected.append(int(j))
        if len(selected) >= k:
            break
    assert selected
    return np.asarray(selected, dtype=int)


def gate_inputs(P):
    return np.column_stack([P, np.abs(P - 0.5), P.std(axis=1), P.max(axis=1) - P.min(axis=1), P.mean(axis=1)])


def predict_gate(X, y, groups, pair_ids, A, B, tr, te, c, drop=None, static=False):
    audit_split(tr, te, y, groups, pair_ids)
    c = c.copy()
    if drop is not None:
        keep = [j for j in range(A.shape[1]) if j != drop]
        A, B = A[:, keep], B[:, keep]
        if drop == 0:
            c["Alpha"] = 0.0
    alpha = c["Alpha"]
    n, m = A.shape
    ZA = gate_inputs(A)
    ZB = gate_inputs(B)
    selected = []

    if c["K"] > 0 and not static:
        # Strict training-fold median imputation before feature screening
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_imp = np.where(np.isnan(X[tr]), med, X[tr])
        Xte_imp = np.where(np.isnan(X[te]), med, X[te])
        idx = select_features(Xtr_imp, y[tr], c["K"], c["Corr"])
        ZA = np.column_stack([ZA, Xtr_imp[:, idx]])
        ZB = np.column_stack([ZB, Xte_imp[:, idx]])
        selected = [FEATS_21_NAMES[j] for j in idx]

    if static:
        U = np.ones((len(tr), 1))
        V = np.ones((len(te), 1))
    else:
        sc = StandardScaler()
        ZA = np.clip(sc.fit_transform(ZA), -5, 5)
        ZB = np.clip(sc.transform(ZB), -5, 5)
        U = np.column_stack([np.ones(n), ZA])
        V = np.column_stack([np.ones(len(te)), ZB])

    d = U.shape[1]
    penalty = np.full((d, m), c["Reg"])
    penalty[0, :] = c["Intercept"]
    yt = y[tr]

    def objective(theta):
        W = theta.reshape(d, m)
        w = softmax(U @ W, axis=1)
        q = np.sum(w * A, axis=1)
        p = np.clip(alpha * A[:, 0] + (1.0 - alpha) * q, EPS, 1.0 - EPS)
        loss = -np.mean(yt * np.log(p) + (1.0 - yt) * np.log1p(-p))
        loss += 0.5 * np.sum(penalty * W ** 2)
        dp = ((p - yt) / (p * (1.0 - p))) / n
        dlogits = (1.0 - alpha) * dp[:, None] * w * (A - q[:, None])
        grad = U.T @ dlogits + penalty * W
        return float(loss), grad.ravel()

    res = minimize(objective, np.zeros(d * m), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
    assert np.isfinite(res.x).all()
    weights = (1.0 - alpha) * softmax(V @ res.x.reshape(d, m), axis=1)
    weights[:, 0] += alpha
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.all(weights[:, 0] >= alpha - 1e-10)
    p = np.clip(np.sum(weights * B, axis=1), EPS, 1.0 - EPS)
    return p, weights, bool(res.success), selected


def choose_thresholds(yt, p):
    """Exact Experiment 32 validation-only threshold selection."""
    pred = p[:, None] >= GRID[None, :]
    pos = yt[:, None] == 1
    neg = ~pos
    tp = np.sum(pred & pos, axis=0).astype(float)
    fp = np.sum(pred & neg, axis=0).astype(float)
    fn = np.sum(yt == 1) - tp
    tn = np.sum(yt == 0) - fp
    recall = tp / np.maximum(tp + fn, 1.0)
    fpr = fp / np.maximum(fp + tn, 1.0)
    f1 = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0)
    f2 = 5.0 * tp / np.maximum(5.0 * tp + 4.0 * fn + fp, 1.0)
    acc = (tp + tn) / len(yt)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, den, out=np.zeros_like(tp), where=den > 0)
    violation = np.maximum(MIN_RECALL - recall, 0.0) + np.maximum(fpr - MAX_FPR, 0.0)

    z = pd.DataFrame({
        "Threshold": GRID, "Accuracy": acc, "Recall": recall, "FPR": fpr,
        "F1": f1, "F2": f2, "MCC": mcc, "Violation": violation,
        "Distance_050": np.abs(GRID - 0.5), "Cost": (fp + 1.5 * fn) / len(yt),
    })

    def best(frame, cols, asc):
        return frame.sort_values(cols, ascending=asc, kind="stable").iloc[0]

    a = best(z, ["Accuracy", "F1", "Distance_050"], [False, False, True])
    b = best(z, ["F1", "MCC", "Accuracy"], [False, False, False])
    c = best(z, ["F2", "MCC", "Accuracy"], [False, False, False])
    d = best(z, ["MCC", "F1", "Accuracy"], [False, False, False])
    feas_fpr = z[z.FPR <= MAX_FPR]
    if len(feas_fpr):
        e = best(feas_fpr, ["Recall", "F1", "FPR"], [False, False, True])
        cost = best(feas_fpr, ["Cost", "MCC", "Recall"], [True, False, False])
    else:
        e = best(z, ["FPR", "Recall", "F1"], [True, False, False])
        cost = best(z, ["FPR", "Cost", "MCC"], [True, True, False])
    feas = z[(z.Recall >= MIN_RECALL) & (z.FPR <= MAX_FPR)]
    if len(feas):
        bal = best(feas, ["MCC", "F1", "Accuracy", "Distance_050"], [False, False, False, True])
    else:
        bal = best(z, ["Violation", "MCC", "F1", "Accuracy"], [True, False, False, False])

    thresholds = {
        "Fixed_0.500": 0.500,
        "Fixed_0.333": 0.333,
        "Inner_Accuracy": float(a.Threshold),
        "Inner_F1": float(b.Threshold),
        "Inner_F2": float(c.Threshold),
        "Inner_MCC": float(d.Threshold),
        "Inner_FPR25": float(e.Threshold),
        "Inner_Balanced": float(bal.Threshold),
        "Inner_Cost": float(cost.Threshold),
    }
    scores = {
        "Balanced_Feasible": bool(len(feas)),
        "Balanced_Violation": float(bal.Violation),
        "Balanced_MCC": float(bal.MCC),
        "Balanced_F1": float(bal.F1),
        "Balanced_Recall": float(bal.Recall),
        "Balanced_FPR": float(bal.FPR),
        "AP": float(average_precision_score(yt, p)),
        "Brier": float(brier_score_loss(yt, p)),
    }
    return thresholds, scores


def inner_prediction(X, y, groups, pair_ids, parts, c, drop=None, static=False):
    n = sum(len(z["pos"]) for z in parts)
    p = np.full(n, np.nan)
    ok = True
    for z in parts:
        pred, _, s, _ = predict_gate(X, y, groups, pair_ids, z["A"], z["B"], z["tr"], z["va"], c, drop=drop, static=static)
        p[z["pos"]] = pred
        ok = ok and s
    assert np.isfinite(p).all()
    return p, ok


def select_best_candidate(X, y, groups, pair_ids, parts, yt, candidate_list, drop=None, static=False):
    trials = []
    preds = {}
    for i, c in enumerate(candidate_list):
        p, ok = inner_prediction(X, y, groups, pair_ids, parts, c, drop=drop, static=static)
        _, sc = choose_thresholds(yt, p)
        trials.append({"Candidate": i, "Success": ok, **c, **sc})
        preds[i] = p
    df_t = pd.DataFrame(trials)
    valid = df_t[df_t["Success"]]
    if len(valid) == 0:
        valid = df_t
    best = valid.sort_values(
        ["Balanced_Feasible", "Balanced_Violation", "Balanced_MCC", "Balanced_F1", "AP", "Brier"],
        ascending=[False, True, False, False, False, True],
        kind="stable",
    ).iloc[0]
    idx = int(best["Candidate"])
    return candidate_list[idx].copy(), preds[idx], df_t


def eval_fold_metrics(yt, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return {
        "ROC_AUC": float(roc_auc_score(yt, p)),
        "AP": float(average_precision_score(yt, p)),
        "Accuracy": float(accuracy_score(yt, pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(yt, pred)),
        "Precision": float(precision_score(yt, pred, zero_division=0)),
        "Recall": float(recall_score(yt, pred, zero_division=0)),
        "Specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "F1": float(f1_score(yt, pred, zero_division=0)),
        "Weighted_F1": float(f1_score(yt, pred, average="weighted", zero_division=0)),
        "MCC": float(matthews_corrcoef(yt, pred)),
        "FPR": float(fp / (fp + tn)) if (fp + tn) else np.nan,
        "Brier": float(brier_score_loss(yt, p)),
        "LogLoss": float(log_loss(yt, np.clip(p, EPS, 1.0 - EPS), labels=[0, 1])),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def variant_fixed_cfg(full_cfg, variant_name):
    drop, static, force_k0, force_a0 = ABLATION_VARIANTS[variant_name]
    c = full_cfg.copy()
    if force_k0:
        c["K"] = 0
    if force_a0:
        c["Alpha"] = 0.0
    return c, drop, static


def variant_opt_candidates(variant_name):
    drop, static, force_k0, force_a0 = ABLATION_VARIANTS[variant_name]
    if static and force_a0:
        return [STATIC_CONFIG_EXP32], drop, static
    if static:
        # Tune Alpha in {0.0, 0.2, 0.4, 0.6, 0.8} with K=0, static=True (Reg has no effect when d=1)
        return [dict(Alpha=float(a), Reg=0.03, Intercept=0.002, K=0, Corr=0.90, FN_Cost=1.0) for a in [0.0, 0.20, 0.40, 0.60, 0.80]], drop, static
    cands = []
    for c in CANDIDATES:
        if force_k0 and c["K"] != 0:
            continue
        if force_a0 and c["Alpha"] != 0.0:
            continue
        cands.append(c)
    return cands, drop, static


def run_dataset_experiment(ds_name: str, df: pd.DataFrame, df_splits: pd.DataFrame):
    print(f"\n{'='*80}\nRUNNING STRICT NESTED M18 SUITE ON {ds_name} (N={len(df)})\n{'='*80}", flush=True)
    X = df[FEATS_21_NAMES].to_numpy(float)
    y = df["Class"].to_numpy(int)
    groups = df["Canonical_Company_ID"].to_numpy()
    pair_ids = df["Pair_ID"].to_numpy()
    sub_sp = df_splits[df_splits["Dataset"] == ds_name]

    oof_rows = []
    config_rows = []
    weight_rows = []
    timing_rows = []

    for rep in (1, 2):
        for fld in range(1, 6):
            t_fold0 = time.monotonic()
            tag = f"R{rep}_F{fld}"
            fsp = sub_sp[(sub_sp["Repeat"] == rep) & (sub_sp["Fold"] == fld)]
            tr = np.sort(fsp[fsp["Partition"] == "Train"]["Row_ID"].to_numpy(int))
            te = np.sort(fsp[fsp["Partition"] == "Test"]["Row_ID"].to_numpy(int))
            audit_split(tr, te, y, groups, pair_ids)

            # 1. Strict nested inner cross-fitting (exact Exp 32)
            parts = []
            inner_cv = group_splits(tr, X, y, groups, pair_ids, 50000 + rep * 100 + fld, n_splits=2)
            t_inner_base = 0.0
            for k, (ia, ib) in enumerate(inner_cv):
                A_in, B_in, tim_in = get_base_matrix(
                    ds_name, X, y, groups, pair_ids, tr[ia], tr[ib], 91000 + k, f"{tag}_Inner{k+1}"
                )
                for bv in tim_in.values():
                    t_inner_base += bv["oof_sec"] + bv["full_sec"]
                parts.append({"A": A_in, "B": B_in, "tr": tr[ia], "va": tr[ib], "pos": ib})

            yt = y[tr]

            # 2. Outer base OOF & test predictions (exact Exp 32)
            A_out, B_out, tim_out = get_base_matrix(
                ds_name, X, y, groups, pair_ids, tr, te, 92000 + rep * 100 + fld, f"{tag}_Outer"
            )
            t_outer_base = sum(bv["oof_sec"] + bv["full_sec"] for bv in tim_out.values())

            # 3. Inner candidate selection for Full M18
            t_gate0 = time.monotonic()
            full_cfg, inner_m18, _ = select_best_candidate(X, y, groups, pair_ids, parts, yt, CANDIDATES)
            t_gate_select = time.monotonic() - t_gate0

            # 4. Inner predictions for base learners + Equal Voting + Static_Weighted (Exp 32)
            inner_preds = {
                "TabPFN": np.full(len(tr), np.nan),
                "XGBoost": np.full(len(tr), np.nan),
                "Random_Forest": np.full(len(tr), np.nan),
                "Bagging": np.full(len(tr), np.nan),
                "Equal_Voting": np.full(len(tr), np.nan),
            }
            for z in parts:
                pos = z["pos"]
                inner_preds["TabPFN"][pos] = z["B"][:, 0]
                inner_preds["XGBoost"][pos] = z["B"][:, 1]
                inner_preds["Random_Forest"][pos] = z["B"][:, 2]
                inner_preds["Bagging"][pos] = z["B"][:, 3]
                inner_preds["Equal_Voting"][pos] = z["B"].mean(axis=1)

            inner_preds["M18_Hybrid"] = inner_m18
            inner_preds["Static_Weighted"], _ = inner_prediction(
                X, y, groups, pair_ids, parts, STATIC_CONFIG_EXP32, drop=None, static=True
            )

            outer_preds = {
                "TabPFN": B_out[:, 0],
                "XGBoost": B_out[:, 1],
                "Random_Forest": B_out[:, 2],
                "Bagging": B_out[:, 3],
                "Equal_Voting": B_out.mean(axis=1),
            }

            # Outer fit for M18_Hybrid and Static_Weighted
            t_m18_out0 = time.monotonic()
            p_m18, w_m18, ok_m18, fs_m18 = predict_gate(X, y, groups, pair_ids, A_out, B_out, tr, te, full_cfg)
            t_m18_out = time.monotonic() - t_m18_out0
            outer_preds["M18_Hybrid"] = p_m18
            p_stat, w_stat, ok_stat, _ = predict_gate(X, y, groups, pair_ids, A_out, B_out, tr, te, STATIC_CONFIG_EXP32, static=True)
            outer_preds["Static_Weighted"] = p_stat

            # Record weights for M18_Hybrid and Static_Weighted
            for m_w, w_mat in [("M18_Hybrid", w_m18), ("Static_Weighted", w_stat)]:
                for i_row, row_idx in enumerate(te):
                    weight_rows.append({
                        "Dataset": ds_name, "Repeat": rep, "Fold": fld,
                        "Row_ID": int(row_idx), "Pair_ID": pair_ids[row_idx],
                        "Class": int(y[row_idx]), "Model": m_w,
                        "W_TabPFN": float(w_mat[i_row, 0]),
                        "W_XGBoost": float(w_mat[i_row, 1]),
                        "W_RF": float(w_mat[i_row, 2]),
                        "W_Bagging": float(w_mat[i_row, 3]),
                    })

            # 5. Fixed-configuration ablations (exact Exp 34)
            ablation_inner = {}
            ablation_outer = {}
            ablation_cfgs = {}

            for vname in ABLATION_VARIANTS:
                if vname == "M18_Hybrid":
                    continue
                if vname == "Static_Weighted_Unconstrained":
                    # Identical to Static_Weighted
                    ablation_inner[f"FixedAbl__{vname}"] = inner_preds["Static_Weighted"]
                    ablation_outer[f"FixedAbl__{vname}"] = outer_preds["Static_Weighted"]
                    ablation_cfgs[f"FixedAbl__{vname}"] = (STATIC_CONFIG_EXP32, [])
                    continue
                cfg_v, drop_v, static_v = variant_fixed_cfg(full_cfg, vname)
                p_in_v, _ = inner_prediction(X, y, groups, pair_ids, parts, cfg_v, drop=drop_v, static=static_v)
                p_out_v, _, _, fs_v = predict_gate(X, y, groups, pair_ids, A_out, B_out, tr, te, cfg_v, drop=drop_v, static=static_v)
                ablation_inner[f"FixedAbl__{vname}"] = p_in_v
                ablation_outer[f"FixedAbl__{vname}"] = p_out_v
                ablation_cfgs[f"FixedAbl__{vname}"] = (cfg_v, fs_v)

            # 6. Independently-optimized ablations
            for vname in ABLATION_VARIANTS:
                if vname == "M18_Hybrid":
                    continue
                if vname == "Static_Weighted_Unconstrained":
                    continue
                cands_v, drop_v, static_v = variant_opt_candidates(vname)
                best_cv, p_in_v, _ = select_best_candidate(X, y, groups, pair_ids, parts, yt, cands_v, drop=drop_v, static=static_v)
                p_out_v, _, _, fs_v = predict_gate(X, y, groups, pair_ids, A_out, B_out, tr, te, best_cv, drop=drop_v, static=static_v)
                opt_name = "Static_Weighted_TunedAlpha" if vname == "Static_Weighted_FixedAlpha" else vname
                ablation_inner[f"OptAbl__{opt_name}"] = p_in_v
                ablation_outer[f"OptAbl__{opt_name}"] = p_out_v
                ablation_cfgs[f"OptAbl__{opt_name}"] = (best_cv, fs_v)

            # Record configs
            config_rows.append({
                "Dataset": ds_name, "Repeat": rep, "Fold": fld, "Model": "M18_Hybrid", "Regime": "Primary",
                **full_cfg, "Selected_Features": " | ".join(fs_m18), "N_Selected_Features": len(fs_m18),
            })
            config_rows.append({
                "Dataset": ds_name, "Repeat": rep, "Fold": fld, "Model": "Static_Weighted", "Regime": "Primary",
                **STATIC_CONFIG_EXP32, "Selected_Features": "", "N_Selected_Features": 0,
            })
            for k_abl, (c_abl, fs_abl) in ablation_cfgs.items():
                reg_lbl, mod_lbl = k_abl.split("__", 1)
                config_rows.append({
                    "Dataset": ds_name, "Repeat": rep, "Fold": fld, "Model": mod_lbl, "Regime": reg_lbl,
                    **c_abl, "Selected_Features": " | ".join(fs_abl), "N_Selected_Features": len(fs_abl),
                })

            # 7. Thresholds & OOF predictions for ALL models (primary 7 + all ablations)
            all_inner = {**inner_preds, **ablation_inner}
            all_outer = {**outer_preds, **ablation_outer}

            for mname, p_te in all_outer.items():
                thrs, _ = choose_thresholds(yt, all_inner[mname])
                if mname in PRIMARY_7_MODELS:
                    suite = "Primary_7"
                    clean_model = mname
                else:
                    suite, clean_model = mname.split("__", 1)
                for i_row, row_idx in enumerate(te):
                    r_meta = df.iloc[row_idx]
                    oof_rows.append({
                        "Dataset": ds_name,
                        "Suite": suite,
                        "Model": clean_model,
                        "Repeat": rep,
                        "Fold": fld,
                        "Row_ID": int(row_idx),
                        "Pair_ID": r_meta["Pair_ID"],
                        "Canonical_Company_ID": r_meta["Canonical_Company_ID"],
                        "Company_Name": r_meta["Company_Name"],
                        "Reporting_Period": r_meta["Reporting_Period"],
                        "Actual": int(y[row_idx]),
                        "Probability": float(p_te[i_row]),
                        **{f"Thr_{pol}": float(thrs[pol]) for pol in REPORT_POLICIES},
                    })

            t_fold = time.monotonic() - t_fold0
            timing_rows.append({
                "Dataset": ds_name, "Repeat": rep, "Fold": fld,
                "TabPFN_Outer_FitPred_Sec": tim_out["TabPFN"]["full_sec"],
                "XGBoost_Outer_FitPred_Sec": tim_out["XGBoost"]["full_sec"],
                "RF_Outer_FitPred_Sec": tim_out["RF"]["full_sec"],
                "Bagging_Outer_FitPred_Sec": tim_out["Bagging"]["full_sec"],
                "Inner_Base_Total_Sec": t_inner_base,
                "Outer_Base_Total_Sec": t_outer_base,
                "M18_Inner_Gate_Search_Sec": t_gate_select,
                "M18_Outer_Gate_FitPred_Sec": t_m18_out,
                "Total_Fold_Wall_Sec": t_fold,
            })
            auc_m18 = roc_auc_score(y[te], p_m18)
            auc_tab = roc_auc_score(y[te], B_out[:, 0])
            print(
                f"  {ds_name} {tag} | M18 AUC={auc_m18:.4f} (Alpha={full_cfg['Alpha']}, Reg={full_cfg['Reg']}, K={full_cfg['K']}) "
                f"| TabPFN AUC={auc_tab:.4f} | wall={t_fold:.1f}s",
                flush=True,
            )

    return pd.DataFrame(oof_rows), pd.DataFrame(config_rows), pd.DataFrame(weight_rows), pd.DataFrame(timing_rows)


def summarize_suite(df_oof: pd.DataFrame, suite_filter: str, eval_subset_name: str = None):
    sub = df_oof[df_oof["Suite"] == suite_filter].copy()
    if eval_subset_name == "Common_149_Pairs":
        sub = sub[sub["Pair_ID"] != "COMP_042"].copy()

    fold_records = []
    pooled_records = []

    for (ds, model), grp in sub.groupby(["Dataset", "Model"], sort=False):
        eval_label = eval_subset_name or ds
        for pol in REPORT_POLICIES:
            tcol = f"Thr_{pol}"
            # Fold-level metrics (10 outer folds)
            f_mets = []
            for (rep, fld), fg in grp.groupby(["Repeat", "Fold"]):
                m = eval_fold_metrics(fg["Actual"].to_numpy(int), fg["Probability"].to_numpy(float), fg[tcol].to_numpy(float))
                m.update({"Dataset": ds, "Eval_Set": eval_label, "Model": model, "Policy": pol, "Repeat": rep, "Fold": fld, "Threshold_Mean": float(fg[tcol].iloc[0])})
                f_mets.append(m)
                fold_records.append(m)
            df_fm = pd.DataFrame(f_mets)
            # Pooled metrics across all 2N out-of-fold predictions
            pm = eval_fold_metrics(grp["Actual"].to_numpy(int), grp["Probability"].to_numpy(float), grp[tcol].to_numpy(float))
            pooled_row = {
                "Dataset": ds, "Eval_Set": eval_label, "Model": model, "Policy": pol,
                "N_Pooled_Predictions": len(grp),
                "Threshold_Mean": float(df_fm["Threshold_Mean"].mean()),
                "Threshold_SD": float(df_fm["Threshold_Mean"].std()),
            }
            for met_name in ["ROC_AUC", "AP", "Accuracy", "Balanced_Accuracy", "Precision", "Recall", "Specificity", "F1", "Weighted_F1", "MCC", "FPR", "Brier", "LogLoss"]:
                pooled_row[f"FoldMean_{met_name}"] = float(df_fm[met_name].mean())
                pooled_row[f"FoldSD_{met_name}"] = float(df_fm[met_name].std())
                pooled_row[f"Pooled_{met_name}"] = float(pm[met_name])
            for cnt in ["TN", "FP", "FN", "TP"]:
                pooled_row[f"Pooled_{cnt}"] = int(pm[cnt])
            pooled_records.append(pooled_row)

    return pd.DataFrame(pooled_records), pd.DataFrame(fold_records)


def main():
    t_all = time.monotonic()
    df149 = pd.read_csv(OUT / "03_matched_dataset_149_pairs.csv", encoding="utf-8-sig")
    df150 = pd.read_csv(OUT / "04_matched_dataset_150_pairs.csv", encoding="utf-8-sig")
    df_splits = pd.read_csv(OUT / "07_validation_partitions.csv", encoding="utf-8-sig")

    oof149, cfg149, w149, tim149 = run_dataset_experiment("C149", df149, df_splits)
    oof150, cfg150, w150, tim150 = run_dataset_experiment("C150", df150, df_splits)

    df_oof = pd.concat([oof149, oof150], ignore_index=True)
    df_cfg = pd.concat([cfg149, cfg150], ignore_index=True)
    df_w = pd.concat([w149, w150], ignore_index=True)
    df_tim = pd.concat([tim149, tim150], ignore_index=True)

    # Save complete OOF predictions (all suites, both repeats, both datasets)
    df_oof.to_csv(OUT / "09_complete_oof_predictions.csv", index=False, encoding="utf-8-sig")
    df_cfg.to_csv(OUT / "reproducibility_package" / "selected_configs_and_thresholds.csv", index=False, encoding="utf-8-sig")
    df_w.to_csv(OUT / "reproducibility_package" / "dynamic_gate_weights.csv", index=False, encoding="utf-8-sig")
    df_tim.to_csv(OUT / "reproducibility_package" / "runtime_benchmarks.csv", index=False, encoding="utf-8-sig")

    # Summarize Primary 7 models: C149, C150, and C150 evaluated on Common_149_Pairs
    sum_p7, fold_p7 = summarize_suite(df_oof, "Primary_7")
    sum_c150_common, _ = summarize_suite(df_oof[df_oof["Dataset"] == "C150"], "Primary_7", eval_subset_name="Common_149_Pairs")
    sum_all_p7 = pd.concat([sum_p7, sum_c150_common], ignore_index=True)

    # Side-by-side C149 vs C150 vs C150_on_Common149 comparison table (threshold-independent + Inner_Accuracy + Inner_FPR25 + Fixed_0.500)
    key_pols = ["Fixed_0.500", "Inner_Accuracy", "Inner_FPR25", "Inner_Balanced"]
    cmp_rows = []
    for pol in key_pols:
        for model in PRIMARY_7_MODELS:
            r149 = sum_p7[(sum_p7["Dataset"] == "C149") & (sum_p7["Model"] == model) & (sum_p7["Policy"] == pol)].iloc[0]
            r150 = sum_p7[(sum_p7["Dataset"] == "C150") & (sum_p7["Model"] == model) & (sum_p7["Policy"] == pol)].iloc[0]
            rc149 = sum_c150_common[(sum_c150_common["Model"] == model) & (sum_c150_common["Policy"] == pol)].iloc[0]
            cmp_rows.append({
                "Policy": pol, "Model": model,
                "C149_Fold_AUC": r149["FoldMean_ROC_AUC"], "C150_Fold_AUC": r150["FoldMean_ROC_AUC"],
                "C150_Common149_Fold_AUC": rc149["FoldMean_ROC_AUC"], "Delta_C150_vs_C149_Fold_AUC": r150["FoldMean_ROC_AUC"] - r149["FoldMean_ROC_AUC"],
                "C149_Pooled_AUC": r149["Pooled_ROC_AUC"], "C150_Pooled_AUC": r150["Pooled_ROC_AUC"],
                "C150_Common149_Pooled_AUC": rc149["Pooled_ROC_AUC"], "Delta_TrainEffect_Pooled_AUC": rc149["Pooled_ROC_AUC"] - r149["Pooled_ROC_AUC"],
                "C149_Pooled_AP": r149["Pooled_AP"], "C150_Pooled_AP": r150["Pooled_AP"],
                "C149_Pooled_Brier": r149["Pooled_Brier"], "C150_Pooled_Brier": r150["Pooled_Brier"],
                "C149_Pooled_LogLoss": r149["Pooled_LogLoss"], "C150_Pooled_LogLoss": r150["Pooled_LogLoss"],
                "C149_Fold_Acc": r149["FoldMean_Accuracy"], "C150_Fold_Acc": r150["FoldMean_Accuracy"],
                "C149_Fold_Recall": r149["FoldMean_Recall"], "C150_Fold_Recall": r150["FoldMean_Recall"],
                "C149_Fold_FPR": r149["FoldMean_FPR"], "C150_Fold_FPR": r150["FoldMean_FPR"],
                "C149_Fold_F1": r149["FoldMean_F1"], "C150_Fold_F1": r150["FoldMean_F1"],
            })
    df_cmp = pd.DataFrame(cmp_rows)

    # Load Primary Experiment 32 benchmark for cross-design comparison sheet
    e32 = pd.read_excel(ADV / "Experiment_32" / "Experiment_32_Results_COMPLETE.xlsx", sheet_name="Summary")
    e32_sub = e32[e32["Model"].isin(PRIMARY_7_MODELS) & e32["Policy"].isin(key_pols)].copy()

    # Timing summary
    tim_sum = df_tim.groupby("Dataset", as_index=False).mean(numeric_only=True)

    with pd.ExcelWriter(OUT / "10_model_performance_149_vs_150.xlsx", engine="openpyxl") as writer:
        sum_all_p7.to_excel(writer, sheet_name="All_Models_Policies_Summary", index=False)
        df_cmp.to_excel(writer, sheet_name="C149_vs_C150_vs_Common149", index=False)
        fold_p7.to_excel(writer, sheet_name="Fold_Level_Metrics", index=False)
        e32_sub.to_excel(writer, sheet_name="Primary_Exp32_Benchmark", index=False)
        tim_sum.to_excel(writer, sheet_name="Runtime_Summary_Sec", index=False)
        df_cfg[df_cfg["Regime"] == "Primary"].to_excel(writer, sheet_name="Selected_M18_Configs", index=False)

    # Build 13_ablation_results.xlsx (Fixed-Config AND Independently-Optimized)
    # Include Full M18_Hybrid and Equal_Voting alongside each ablation suite
    df_fix_oof = pd.concat([
        df_oof[df_oof["Suite"] == "FixedAbl"],
        df_oof[(df_oof["Suite"] == "Primary_7") & (df_oof["Model"].isin(["M18_Hybrid", "Equal_Voting"]))].assign(Suite="FixedAbl"),
    ], ignore_index=True)
    df_opt_oof = pd.concat([
        df_oof[df_oof["Suite"] == "OptAbl"],
        df_oof[(df_oof["Suite"] == "Primary_7") & (df_oof["Model"].isin(["M18_Hybrid", "Equal_Voting", "Static_Weighted"]))].assign(Suite="OptAbl"),
    ], ignore_index=True)

    sum_fix, fold_fix = summarize_suite(df_fix_oof, "FixedAbl")
    sum_opt, fold_opt = summarize_suite(df_opt_oof, "OptAbl")

    # Compute paired deltas (Full M18 - Ablated Variant) for both regimes
    def compute_ablation_deltas(sum_df, regime_name):
        drows = []
        for ds in ("C149", "C150"):
            for pol in ["Fixed_0.500", "Inner_Accuracy", "Inner_FPR25"]:
                ref = sum_df[(sum_df["Dataset"] == ds) & (sum_df["Policy"] == pol) & (sum_df["Model"] == "M18_Hybrid")].iloc[0]
                for _, row in sum_df[(sum_df["Dataset"] == ds) & (sum_df["Policy"] == pol)].iterrows():
                    if row["Model"] == "M18_Hybrid":
                        continue
                    drows.append({
                        "Regime": regime_name, "Dataset": ds, "Policy": pol,
                        "Ablated_Variant": row["Model"],
                        "Delta_Pooled_ROC_AUC": ref["Pooled_ROC_AUC"] - row["Pooled_ROC_AUC"],
                        "Delta_Pooled_AP": ref["Pooled_AP"] - row["Pooled_AP"],
                        "Delta_Pooled_Brier": ref["Pooled_Brier"] - row["Pooled_Brier"],
                        "Delta_Pooled_LogLoss": ref["Pooled_LogLoss"] - row["Pooled_LogLoss"],
                        "Delta_FoldMean_Accuracy": ref["FoldMean_Accuracy"] - row["FoldMean_Accuracy"],
                        "Delta_FoldMean_Recall": ref["FoldMean_Recall"] - row["FoldMean_Recall"],
                        "Delta_FoldMean_FPR": ref["FoldMean_FPR"] - row["FoldMean_FPR"],
                    })
        return pd.DataFrame(drows)

    deltas_fix = compute_ablation_deltas(sum_fix, "Fixed_Configuration")
    deltas_opt = compute_ablation_deltas(sum_opt, "Independently_Optimized")

    with pd.ExcelWriter(OUT / "13_ablation_results.xlsx", engine="openpyxl") as writer:
        sum_fix.to_excel(writer, sheet_name="Fixed_Config_Ablation", index=False)
        sum_opt.to_excel(writer, sheet_name="Indep_Opt_Ablation", index=False)
        deltas_fix.to_excel(writer, sheet_name="Fixed_Config_Deltas", index=False)
        deltas_opt.to_excel(writer, sheet_name="Indep_Opt_Deltas", index=False)
        df_cfg[df_cfg["Regime"].isin(["FixedAbl", "OptAbl"])].to_excel(writer, sheet_name="Ablation_Configs", index=False)

    print(f"\nCOMPLETED ALL NESTED M18 + ABLATION EXPERIMENTS IN {(time.monotonic() - t_all)/60:.2f} min!")
    print("\n=== PRIMARY 7 MODELS SUMMARY (Threshold-Independent + Inner_Accuracy) ===")
    view = sum_p7[sum_p7["Policy"] == "Inner_Accuracy"][[
        "Dataset", "Model", "FoldMean_ROC_AUC", "Pooled_ROC_AUC", "Pooled_AP",
        "Pooled_Brier", "Pooled_LogLoss", "FoldMean_Accuracy", "FoldMean_Recall", "FoldMean_FPR"
    ]]
    print(view.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
