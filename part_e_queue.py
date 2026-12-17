
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def build_queues():
    # Load input files
    extractions = pd.read_csv(OUTPUTS / "extraction_results.csv")
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv")
    churn_scores = pd.read_csv(OUTPUTS / "churn_scores.csv")
    features = pd.read_csv(OUTPUTS / "subscriber_features.csv")

    # Keep only accepted extractions
    accepted = extractions[
        extractions["status"] == "accepted"
    ].copy()

    # Attach ticket creation date and subscriber ID
    accepted = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="inner",
        validate="one_to_one"
    )

    # Attach risk band and churn probability
    accepted = accepted.merge(
        churn_scores[
            ["subscriber_id", "risk_band", "churn_probability"]
        ],
        on="subscriber_id",
        how="left",
        validate="many_to_one"
    )

    # Sort priorities
    urgency_order = {
        "urgent": 0,
        "normal": 1,
        "low": 2
    }

    risk_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    accepted["urgency_rank"] = accepted["urgency"].map(urgency_order)
    accepted["risk_rank"] = accepted["risk_band"].map(risk_order)

    # Queue 1: Urgency only
    urgency_queue = accepted.sort_values(
        ["urgency_rank", "created_at", "ticket_id"],
        kind="stable"
    ).head(25).copy()

    # Queue 2: Risk aware
    risk_queue = accepted.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"],
        kind="stable"
    ).head(25).copy()

    # Save risk-aware priority queue
    priority_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]

    risk_queue[priority_columns].to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False
    )

    # Calculate churn rate using distinct subscribers
    feature_churn = features.set_index("subscriber_id")["churned"]

    base_churn_rate = float(features["churned"].mean())

    urgency_subscribers = urgency_queue["subscriber_id"].unique()
    risk_subscribers = risk_queue["subscriber_id"].unique()

    urgency_churn_rate = float(
        feature_churn.reindex(urgency_subscribers).mean()
    )

    risk_churn_rate = float(
        feature_churn.reindex(risk_subscribers).mean()
    )

    # Count Low-risk tickets in urgency-only queue
    urgency_low_band_tickets = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    # Evaluation metrics
    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": len(urgency_subscribers),
        "urgency_only_churn_rate": round(urgency_churn_rate, 4),
        "risk_aware_distinct_subscribers": len(risk_subscribers),
        "risk_aware_churn_rate": round(risk_churn_rate, 4),
        "risk_aware_lift": round(
            risk_churn_rate / base_churn_rate, 2
        ),
        "urgency_only_low_band_tickets": urgency_low_band_tickets
    }

    with open(
        OUTPUTS / "queue_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(evaluation, file, indent=4)

    print("Queue evaluation:")
    print(json.dumps(evaluation, indent=4))

    print("\nFirst five risk-aware queue rows:")
    print(risk_queue[priority_columns].head().to_string(index=False))


if __name__ == "__main__":
    build_queues()

