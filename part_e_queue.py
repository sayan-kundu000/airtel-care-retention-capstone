"""Part E5: Urgency-only vs risk-aware priority queue evaluation."""
import json
import os

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    acc = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    df = (
        acc.merge(tickets, on="ticket_id", how="left")
        .merge(scores, on="subscriber_id", how="left")
        .merge(features, on="subscriber_id", how="left")
    )
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["risk_rank"] = df["risk_band"].map(RISK_ORDER)

    urgency_only = df.sort_values(
        ["urgency_rank", "created_at", "ticket_id"],
        ascending=[True, True, True],
    ).head(25).copy()

    risk_aware = df.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"],
        ascending=[True, True, True, True],
    ).head(25).copy()

    queue_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[queue_cols].to_csv("outputs/priority_queue.csv", index=False)

    base_churn_rate = float(features["churned"].mean())
    uo_subs = urgency_only.drop_duplicates(subset=["subscriber_id"])
    ra_subs = risk_aware.drop_duplicates(subset=["subscriber_id"])

    uo_rate = float(uo_subs["churned"].mean())
    ra_rate = float(ra_subs["churned"].mean())

    eval_data = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(uo_subs)),
        "urgency_only_churn_rate": round(uo_rate, 4),
        "risk_aware_distinct_subscribers": int(len(ra_subs)),
        "risk_aware_churn_rate": round(ra_rate, 4),
        "risk_aware_lift": round(ra_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)
    print("Queue evaluation:", eval_data)


if __name__ == "__main__":
    main()
