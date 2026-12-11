"""Part A, Tasks 3, 5 and 6: Audit, clean, hash-verify repeatability and run imputation experiment."""
import csv
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import run_validation_stage, safe_float, safe_int

MISSING_TOKENS = {"", "NA", "null", "None"}


def _is_missing_series(s):
    return s.astype(str).str.strip().isin(MISSING_TOKENS)


def audit_raw_subscribers(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv"):
    """Compute the 14 exact audit checks on raw_subscribers.csv."""
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    plans_df = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].tolist())

    missing_tenure_mask = _is_missing_series(df["tenure_months"])
    missing_charges_mask = _is_missing_series(df["monthly_charges_inr"])
    missing_calls_mask = _is_missing_series(df["support_calls_30d"])
    missing_plan_mask = _is_missing_series(df["plan_id"])

    tenure_vals = [safe_int(v)[1] if not _is_missing_series(pd.Series([v])).iloc[0] and safe_int(v)[0] else None
                   for v in df["tenure_months"]]
    charges_vals = [safe_float(v)[1] if not _is_missing_series(pd.Series([v])).iloc[0] and safe_float(v)[0] else None
                    for v in df["monthly_charges_inr"]]
    billed_vals = [safe_float(v)[1] if not _is_missing_series(pd.Series([v])).iloc[0] and safe_float(v)[0] else None
                   for v in df["total_billed_inr"]]

    tenure_out_of_range = sum(1 for t in tenure_vals if t is not None and not (1 <= t <= 72))
    charges_not_positive = sum(1 for c in charges_vals if c is not None and c <= 0)

    billing_mismatch = 0
    for t, c, b in zip(tenure_vals, charges_vals, billed_vals):
        if t is not None and 1 <= t <= 72 and c is not None and c > 0 and b is not None:
            if abs(b - (t * c)) > 1e-6:
                billing_mismatch += 1

    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    unknown_plan_id = sum(
        1 for p, m in zip(df["plan_id"], missing_plan_mask)
        if not m and p.strip() not in valid_plans
    )

    dedup_exact = df.drop_duplicates(keep="first")
    checks = [
        ("rows", int(len(df))),
        ("exact_duplicate_rows", int(df.duplicated(keep="first").sum())),
        ("key_duplicate_rows_after_exact", int(dedup_exact.duplicated(subset=["subscriber_id"], keep="first").sum())),
        ("missing_tenure_months", int(missing_tenure_mask.sum())),
        ("missing_monthly_charges_inr", int(missing_charges_mask.sum())),
        ("missing_support_calls_30d", int(missing_calls_mask.sum())),
        ("missing_plan_id", int(missing_plan_mask.sum())),
        ("contract_distinct_raw", int(df["contract"].nunique())),
        ("city_distinct_raw", int(df["city"].nunique())),
        ("tenure_out_of_range", int(tenure_out_of_range)),
        ("monthly_charges_not_positive", int(charges_not_positive)),
        ("billing_total_mismatch", int(billing_mismatch)),
        ("unparseable_signup_date", int(unparseable_dates)),
        ("unknown_plan_id", int(unknown_plan_id)),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def _clean_whitespace(val):
    return " ".join(str(val).split())


def clean_subscribers(raw_df, valid_plans):
    """Apply cleaning rules 1-10 on a copy of raw_df and return (clean_df, rejected_rows, stats)."""
    df = raw_df.copy()

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].map(_clean_whitespace)

    # 2. Convert missing tokens in every column except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(list(MISSING_TOKENS), np.nan)

    # 3. Normalise name, phone, contract, city
    df["name"] = df["name"].map(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].map(lambda x: re.sub(r"\D", "", str(x))[-10:] if pd.notna(x) else x)
    df["contract"] = df["contract"].map(
        lambda x: (
            "month-to-month"
            if re.sub(r"\s+", "-", str(x).lower()) == "mnth-to-month"
            else re.sub(r"\s+", "-", str(x).lower())
        ) if pd.notna(x) else x
    )
    df["city"] = df["city"].map(lambda x: x.title() if pd.notna(x) else x)

    # 4. Drop exact duplicates (keep first), then stale key duplicates (keep latest last_updated, tie -> later in file)
    n_before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = n_before_exact - len(df)

    n_before_stale = len(df)
    df["_row_order"] = np.arange(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_row_order"], ascending=[True, True, True])
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").drop(columns=["_row_order"]).copy()
    stale_dropped = n_before_stale - len(df)

    # 5. Reject missing or unknown plan_id
    rejected = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid) or str(pid).strip() == "":
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df.loc[keep_mask].copy()

    # 6. Numeric conversion & out-of-range invalidation
    raw_missing_tenure = df["tenure_months"].isna()
    raw_missing_charges = df["monthly_charges_inr"].isna()
    raw_missing_calls = df["support_calls_30d"].isna()

    for col in ("tenure_months", "monthly_charges_inr", "total_billed_inr",
                "support_calls_30d", "retention_offer_declined", "churned"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # 7. Impute and add boolean flags
    df["tenure_months_imputed"] = raw_missing_tenure | df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = raw_missing_charges | df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = raw_missing_calls | df["support_calls_30d"].isna()

    tenure_median = df["tenure_months"].median()
    calls_median = df["support_calls_30d"].median()
    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(calls_median)

    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # 8. Parse signup_date
    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch (only where neither tenure nor charges were imputed)
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    differs = (df["total_billed_inr"] - (df["tenure_months"] * df["monthly_charges_inr"])).abs() > 1e-6
    df["billing_mismatch"] = neither_imputed & differs

    # 10. Sort, cast integers, select columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for int_col in ("tenure_months", "support_calls_30d", "retention_offer_declined", "churned"):
        df[int_col] = df[int_col].astype(int)

    out_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
        "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
        "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
        "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
    ]
    df = df[out_cols]

    stats = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": int(len(rejected)),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(df)),
    }
    return df, rejected, stats


def clean_tickets_and_usage(clean_sub_ids):
    """Fetch tickets via MockTicketAPI, filter tickets and monthly_usage against clean subscribers."""
    tickets_raw, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tickets_df = pd.DataFrame(tickets_raw)
    ticket_cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
                   "city", "agent_id", "resolution_hours", "text"]

    orphan_tickets = tickets_df[~tickets_df["subscriber_id"].isin(clean_sub_ids)]
    rejected = [
        {"entity": "ticket", "record_id": str(tid), "reason": "orphan_subscriber"}
        for tid in orphan_tickets["ticket_id"].tolist()
    ]

    clean_tickets = tickets_df[tickets_df["subscriber_id"].isin(clean_sub_ids)].copy()
    clean_tickets["created_at"] = pd.to_datetime(clean_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    clean_tickets = clean_tickets.sort_values("ticket_id").reset_index(drop=True)[ticket_cols]

    usage_df = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str, "data_gb": float})
    orphan_usage = usage_df[~usage_df["subscriber_id"].isin(clean_sub_ids)]
    for sid, m in zip(orphan_usage["subscriber_id"].tolist(), orphan_usage["month"].tolist()):
        rejected.append({"entity": "monthly_usage", "record_id": f"{sid}|{m}", "reason": "orphan_subscriber"})

    clean_usage = usage_df[usage_df["subscriber_id"].isin(clean_sub_ids)].copy()
    clean_usage = clean_usage.sort_values(["subscriber_id", "month"]).reset_index(drop=True)

    return clean_tickets, clean_usage, rejected


def run_once():
    """Execute one full cleaning pass and write clean CSVs and rejected_rows.csv."""
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].tolist())

    clean_subs, sub_rejected, sub_stats = clean_subscribers(raw_df, valid_plans)
    clean_subs.to_csv("data/clean/subscribers.csv", index=False)

    clean_sub_ids = set(clean_subs["subscriber_id"].tolist())
    clean_tickets, clean_usage, orphan_rejected = clean_tickets_and_usage(clean_sub_ids)
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = sub_rejected + orphan_rejected
    with open("outputs/rejected_rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["entity", "record_id", "reason"])
        writer.writeheader()
        writer.writerows(all_rejected)

    log = dict(sub_stats)
    log.update({
        "tickets_out": int(len(clean_tickets)),
        "usage_rows_out": int(len(clean_usage)),
        "rejected_tickets": int(sum(1 for r in orphan_rejected if r["entity"] == "ticket")),
        "rejected_usage_rows": int(sum(1 for r in orphan_rejected if r["entity"] == "monthly_usage")),
    })
    return raw_df, clean_subs, log


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_imputation_experiment(clean_subs):
    """Compare global_mean, global_median, and plan_median MAE over 200 masked charges."""
    eligible = clean_subs.loc[~clean_subs["monthly_charges_inr_imputed"],
                              ["subscriber_id", "plan_id", "monthly_charges_inr"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(eligible)
    rng = random.Random(7)
    masked_idx = set(rng.sample(range(n), 200))
    train = eligible.loc[~eligible.index.isin(masked_idx)]
    test = eligible.loc[eligible.index.isin(masked_idx)].copy()

    g_mean = float(train["monthly_charges_inr"].mean())
    g_median = float(train["monthly_charges_inr"].median())
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    actual = test["monthly_charges_inr"].to_numpy()
    mae_mean = float(np.mean(np.abs(actual - g_mean)))
    mae_median = float(np.mean(np.abs(actual - g_median)))
    mae_plan = float(np.mean(np.abs(actual - test["plan_id"].map(p_medians).to_numpy())))

    rows = [
        {"strategy": "global_mean", "mae_inr": round(mae_mean, 2)},
        {"strategy": "global_median", "mae_inr": round(mae_median, 2)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan, 2)},
    ]
    pd.DataFrame(rows).to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    audit_df = audit_raw_subscribers()
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    # First cleaning run
    raw_df, clean_subs, _ = run_once()
    hash1 = sha256_file("data/clean/subscribers.csv")

    # Second cleaning run for repeatability verification
    _, _, log = run_once()
    hash2 = sha256_file("data/clean/subscribers.csv")
    log["sha256_run1"] = hash1
    log["sha256_run2"] = hash2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    # Write combined raw + clean validation_report.csv
    clean_str_df = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    val_rows = run_validation_stage(raw_df.to_dict(orient="records"), "raw")
    val_rows.extend(run_validation_stage(clean_str_df.to_dict(orient="records"), "clean"))
    with open("outputs/validation_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        writer.writeheader()
        writer.writerows(val_rows)

    run_imputation_experiment(clean_subs)
    print("Clean log:", log)


if __name__ == "__main__":
    main()
