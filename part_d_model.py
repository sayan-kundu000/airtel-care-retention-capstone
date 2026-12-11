"""Part D: Churn Model, Leakage Check, Cross-Validation Comparison, Imbalance Handling,
Cost-Optimal Threshold Selection, and Out-of-Fold Scoring."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]


def make_lr():
    return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)


def make_pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")

    # Fill empty ticket counts with 0 before anything else
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    candidates = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES
    X = pd.get_dummies(df[candidates], columns=CATEGORICAL_CANDIDATES, drop_first=True).astype(float)
    y = df["churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Task 1: Split and lazy baseline
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float((y_test == 0).mean()), 4),
        "lazy_recall": 0.0,
    }

    # Task 2: Leakage scan (11 rows) and leakage model comparison
    leak_rows = []
    scan_series = {}
    for col in NUMERIC_CANDIDATES:
        vals = df[col].copy()
        if col == "avg_resolution_hours":
            vals = vals.fillna(vals.median())
        scan_series[col] = vals.to_numpy(dtype=float)

    scan_series["retention_offer_declined"] = df["retention_offer_declined"].to_numpy(dtype=float)
    scan_series["cancellation_reason"] = (
        df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")
    ).astype(float).to_numpy()

    for feat, vals in scan_series.items():
        a = float(roc_auc_score(y, vals))
        auc = max(a, 1.0 - a)
        leak_rows.append({
            "feature": feat,
            "single_feature_auc": round(auc, 4),
            "flagged": bool(auc >= 0.90),
        })
    leak_df = pd.DataFrame(leak_rows).sort_values("single_feature_auc", ascending=False).reset_index(drop=True)
    leak_df.to_csv("outputs/leakage_scan.csv", index=False)

    X_leaks = X.copy()
    X_leaks["retention_offer_declined"] = scan_series["retention_offer_declined"]
    X_leaks["cancellation_reason_present"] = scan_series["cancellation_reason"]
    X_leaks_train = X_leaks.loc[X_train.index]
    X_leaks_test = X_leaks.loc[X_test.index]

    leak_cmp_rows = []
    for variant, X_tr, X_te in [("clean", X_train, X_test), ("with_leaks", X_leaks_train, X_leaks_test)]:
        pipe = make_pipe(make_lr())
        pipe.fit(X_tr, y_train)
        probs = pipe.predict_proba(X_te)[:, 1]
        abs_coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(abs_coefs))
        other_coefs = np.delete(abs_coefs, max_idx)
        leak_cmp_rows.append({
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "largest_abs_coefficient": round(float(abs_coefs[max_idx]), 4),
            "median_abs_other_coefficients": round(float(np.median(other_coefs)), 4),
        })
    pd.DataFrame(leak_cmp_rows).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3: Compare 16 models with 5-fold Stratified CV on training rows
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = [
        ("lr", make_lr()),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=RANDOM_STATE)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
    ]

    cmp_rows = []
    for name, mdl in models:
        res = cross_validate(
            make_pipe(mdl),
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        cmp_rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    pd.DataFrame(cmp_rows).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: Imbalance comparison (none, class_weight_balanced, smote)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    lr_none = make_lr().fit(X_train_scaled, y_train)
    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE).fit(
        X_train_scaled, y_train
    )
    X_smote, y_smote = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_scaled, y_train)
    lr_smote = make_lr().fit(X_smote, y_smote)

    split_baseline["smote_train_rows"] = int(len(y_smote))
    split_baseline["smote_train_churners"] = int(y_smote.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    imb_rows = []
    for strat, fitted_lr in [("none", lr_none), ("class_weight_balanced", lr_bal), ("smote", lr_smote)]:
        preds = fitted_lr.predict(X_test_scaled)
        probs = fitted_lr.predict_proba(X_test_scaled)[:, 1]
        imb_rows.append({
            "strategy": strat,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # Task 5: Threshold table by rupee economics (plain lr on test set)
    test_probs = lr_none.predict_proba(X_test_scaled)[:, 1]
    y_test_arr = y_test.to_numpy()
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    thresh_rows = []
    for thr in thresholds:
        pred = (test_probs >= thr).astype(int)
        tp = int(np.sum((pred == 1) & (y_test_arr == 1)))
        fp = int(np.sum((pred == 1) & (y_test_arr == 0)))
        fn = int(np.sum((pred == 0) & (y_test_arr == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_val = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        net_val = tp * 0.35 * 4800 - (tp + fp) * 500
        thresh_rows.append({
            "threshold": thr,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1_val, 4),
            "net_value_inr": round(float(net_val), 2),
        })
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)

    best_net_row = thresh_df.sort_values(["net_value_inr", "threshold"], ascending=[False, True]).iloc[0]
    best_f1_row = thresh_df.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    chosen_threshold = float(best_net_row["threshold"])
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump({
            "threshold": chosen_threshold,
            "net_value_inr": float(best_net_row["net_value_inr"]),
            "f1_optimal_threshold": float(best_f1_row["threshold"]),
            "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
        }, f, indent=2)

    # Task 6: LR coefficients & OOF churn scores for all 2,388 subscribers
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": [round(float(c), 4) for c in lr_none.coef_[0]],
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_probs_raw = cross_val_predict(make_pipe(make_lr()), X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs = np.round(oof_probs_raw, 4)

    def assign_band(p):
        if p >= chosen_threshold:
            return "High"
        if p >= chosen_threshold / 2.0:
            return "Medium"
        return "Low"

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs,
        "risk_band": [assign_band(p) for p in oof_probs],
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    band_eval = scores_df.assign(churned=y.to_numpy())
    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ("High", "Medium", "Low"):
        sub_b = band_eval[band_eval["risk_band"] == band]
        rows_per_band[band] = int(len(sub_b))
        churn_rate_per_band[band] = round(float(sub_b["churned"].mean()), 4) if len(sub_b) > 0 else 0.0

    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "oof_roc_auc": round(float(roc_auc_score(y, oof_probs_raw)), 4),
            "threshold": chosen_threshold,
            "rows_per_band": rows_per_band,
            "churn_rate_per_band": churn_rate_per_band,
        }, f, indent=2)
    print("Part D model pipeline completed. Chosen threshold:", chosen_threshold)


if __name__ == "__main__":
    main()
