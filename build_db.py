"""Part B, Tasks 1 and 2: Build constrained SQLite database data/care.db and verify constraints."""
import csv
import os
import sqlite3

import pandas as pd


def open_connection(db_path="data/care.db"):
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def build_database(db_path="data/care.db"):
    if os.path.exists(db_path):
        os.remove(db_path)

    con = open_connection(db_path)
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    plans_df = pd.read_csv("data/plans.csv")
    subs_df = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    agents_df = pd.read_csv("data/agents.csv")
    tickets_df = pd.read_csv("data/clean/tickets.csv")
    usage_df = pd.read_csv("data/clean/monthly_usage.csv")

    with con:
        con.executemany(
            "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) VALUES (?, ?, ?, ?, ?)",
            plans_df[["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]].itertuples(index=False, name=None),
        )

        sub_rows = []
        for r in subs_df.itertuples(index=False):
            sub_rows.append((
                r.subscriber_id,
                r.name,
                str(r.phone),
                r.city,
                r.plan_id,
                r.contract,
                int(r.tenure_months),
                float(r.monthly_charges_inr),
                int(r.support_calls_30d),
                1 if r.autopay == "Yes" else 0,
                None if pd.isna(r.signup_date) or str(r.signup_date).strip() == "" else str(r.signup_date),
                None if pd.isna(r.cancellation_reason) or str(r.cancellation_reason).strip() == "" else str(r.cancellation_reason),
                int(r.retention_offer_declined),
                int(r.churned),
            ))
        con.executemany(
            """INSERT INTO subscribers
               (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr,
                support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            sub_rows,
        )

        con.executemany(
            "INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after) VALUES (?, ?, ?, ?, ?)",
            agents_df[["agent_id", "agent_name", "city", "hours_before", "hours_after"]].itertuples(index=False, name=None),
        )

        ticket_rows = []
        for r in tickets_df.itertuples(index=False):
            ticket_rows.append((
                r.ticket_id,
                r.subscriber_id,
                r.created_at,
                r.category,
                r.channel,
                r.priority,
                r.city,
                r.agent_id,
                None if pd.isna(r.resolution_hours) else float(r.resolution_hours),
                r.text,
            ))
        con.executemany(
            """INSERT INTO tickets
               (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ticket_rows,
        )

        con.executemany(
            "INSERT INTO monthly_usage (subscriber_id, month, data_gb) VALUES (?, ?, ?)",
            usage_df[["subscriber_id", "month", "data_gb"]].itertuples(index=False, name=None),
        )

    counts = []
    for table in ("plans", "subscribers", "agents", "tickets", "monthly_usage"):
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        counts.append({"table": table, "rows": n})

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["table", "rows"])
        w.writeheader()
        w.writerows(counts)

    con.close()
    return counts


def run_constraint_tests(db_path="data/care.db"):
    con = open_connection(db_path)
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]

    results = []

    def try_insert(test_name, sql, params):
        con.execute("BEGIN")
        try:
            con.execute(sql, params)
            results.append({"test": test_name, "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": test_name, "raised": True, "message": str(exc)})
        finally:
            con.rollback()

    base_sub_sql = (
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
        "monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, "
        "retention_offer_declined, churned) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    try_insert(
        "fk_unknown_plan",
        base_sub_sql,
        ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 499.0, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "pk_duplicate",
        base_sub_sql,
        ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "unique_phone",
        base_sub_sql,
        ("S9992", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "not_null_name",
        base_sub_sql,
        ("S9993", None, "9000000003", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "fk_unknown_subscriber",
        "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("T9999", "S9999", "2026-09-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 10.0, "Test ticket"),
    )

    # Sixth test: defaults check (omit country and support_calls_30d), then rollback
    con.execute("BEGIN")
    try:
        con.execute(
            """INSERT INTO subscribers
               (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr,
                autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ("S9996", "Default Test", "9000000006", "Delhi", "P01", "month-to-month", 12, 299.0, 0, "2025-10-01", None, 0, 0),
        )
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9996'"
        ).fetchone()
        results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={country};support_calls_30d={calls}",
        })
    finally:
        con.rollback()

    con.close()

    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["test", "raised", "message"])
        w.writeheader()
        w.writerows(results)
    return results


def main():
    counts = build_database()
    print("DB counts:", counts)
    tests = run_constraint_tests()
    print("Constraint tests:", len(tests))


if __name__ == "__main__":
    main()
