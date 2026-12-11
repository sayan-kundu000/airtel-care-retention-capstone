"""Part B, Task 4: Reconcile SQL answers against pandas and DuckDB, copy subscriber_features.csv,
and record unpaged q01 row count and engine timing comparison.
SQLite rounds a half away from zero while pandas rounds it to the even digit,
so the two engines can differ by 0.01 on an exact half (e.g., S1861: -15.63 vs -15.62)."""
import os
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


def _frames_match(df_sql, df_other):
    if list(df_sql.columns) != list(df_other.columns) or len(df_sql) != len(df_other):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col]
        s2 = df_other[col]
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            a = s1.to_numpy(dtype=float)
            b = s2.to_numpy(dtype=float)
            if not np.all(np.isclose(a, b, atol=0.01 + 1e-9, rtol=0, equal_nan=True)):
                return False
        else:
            if not s1.astype(str).equals(s2.astype(str)):
                return False
    return True


def pandas_q02(plans_df, subs_df):
    merged = plans_df.merge(subs_df, on="plan_id", how="inner")
    grp = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
    )
    grp["churn_rate_pct"] = (100.0 * grp["churn_sum"] / grp["subscribers"]).round(2)
    grp["avg_charges_inr"] = grp["avg_charges_inr"].round(2)
    return grp[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans_df, subs_df):
    counts = subs_df.groupby("plan_id", as_index=False)["subscriber_id"].count().rename(columns={"subscriber_id": "subscribers"})
    out = plans_df[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets_df):
    b = set(tickets_df.loc[tickets_df["category"] == "billing", "subscriber_id"])
    r = set(tickets_df.loc[tickets_df["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(b) + len(r),
        "n_union": len(b | r),
        "n_intersect": len(b & r),
        "n_billing_only": len(b - r),
    }])


def pandas_q07(subs_df):
    df = subs_df[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).reset_index(drop=True)
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    out = df[df["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    return out[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]


def pandas_q08(usage_df):
    df = usage_df.sort_values(["subscriber_id", "month"]).copy()
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    oct_df = df[df["month"] == "2026-10"].copy()
    oct_df["usage_oct_gb"] = oct_df["data_gb"]
    oct_df["usage_change_pct"] = (100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]).round(2)
    return (
        oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )


def duckdb_q07(subscribers):
    query = """
        WITH ranked AS (
            SELECT city,
                   subscriber_id,
                   monthly_charges_inr,
                   ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                   RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                   DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                   ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
    """
    return duckdb.sql(query).df()


def duckdb_q08(monthly_usage):
    query = """
        WITH usage_win AS (
            SELECT subscriber_id,
                   month,
                   data_gb AS usage_oct_gb,
                   LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS usage_sep_gb,
                   ROUND(AVG(data_gb) OVER (
                       PARTITION BY subscriber_id
                       ORDER BY month ASC
                       ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                   ), 2) AS usage_3m_avg_gb
            FROM monthly_usage
        )
        SELECT subscriber_id,
               usage_oct_gb,
               usage_sep_gb,
               ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
               usage_3m_avg_gb
        FROM usage_win
        WHERE month = '2026-10'
        ORDER BY subscriber_id ASC
    """
    return duckdb.sql(query).df()


def _extract_named_sql(name):
    import re
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    mapping = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}
    return mapping[name]


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists("outputs/sql_q09_features.csv"):
        shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    plans_df = pd.read_csv("data/plans.csv")
    subs_df = pd.read_csv("data/clean/subscribers.csv")
    tickets_df = pd.read_csv("data/clean/tickets.csv")
    usage_df = pd.read_csv("data/clean/monthly_usage.csv")

    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

    reconcile_rows = []
    for name, df_sql, df_pd in [
        ("q02", sql_q02, pandas_q02(plans_df, subs_df)),
        ("q03", sql_q03, pandas_q03(plans_df, subs_df)),
        ("q05", sql_q05, pandas_q05(tickets_df)),
        ("q07", sql_q07, pandas_q07(subs_df)),
        ("q08", sql_q08, pandas_q08(usage_df)),
    ]:
        reconcile_rows.append({
            "query": name,
            "engine": "pandas",
            "rows_sql": len(df_sql),
            "rows_other": len(df_pd),
            "match": _frames_match(df_sql, df_pd),
        })

    df_duck_q07 = duckdb_q07(subs_df)
    reconcile_rows.append({
        "query": "q07",
        "engine": "duckdb",
        "rows_sql": len(sql_q07),
        "rows_other": len(df_duck_q07),
        "match": _frames_match(sql_q07, df_duck_q07),
    })

    pd.DataFrame(reconcile_rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # Unpaged q01 count
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    unpaged_count = con.execute(
        """SELECT COUNT(*) FROM subscribers
           WHERE city IN ('Delhi', 'Pune')
             AND monthly_charges_inr BETWEEN 600 AND 900
             AND name LIKE 'A%'"""
    ).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{unpaged_count}\n")

    # Engine timing comparison for q07 and q08
    timings = []
    q07_sql_txt = _extract_named_sql("q07_top_per_city")
    q08_sql_txt = _extract_named_sql("q08_usage_trend")

    for qname, sql_txt, pd_fn, duck_fn in [
        ("q07", q07_sql_txt, lambda: pandas_q07(subs_df), lambda: duckdb_q07(subs_df)),
        ("q08", q08_sql_txt, lambda: pandas_q08(usage_df), lambda: duckdb_q08(usage_df)),
    ]:
        t0 = time.perf_counter()
        pd.read_sql_query(sql_txt, con)
        timings.append({"engine": "sqlite", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        pd_fn()
        timings.append({"engine": "pandas", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        duck_fn()
        timings.append({"engine": "duckdb", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

    con.close()
    pd.DataFrame(timings).to_csv("outputs/engine_comparison.csv", index=False)
    print("Reconciliation:\n", pd.DataFrame(reconcile_rows))
    print("q01_unpaged_rows:", unpaged_count)


if __name__ == "__main__":
    main()
