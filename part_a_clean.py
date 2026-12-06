from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from collections import Counter
from schema_check import SCHEMA, validate_record
import os
import random
import pandas as pd
import re
import hashlib
import json
import shutil
import tempfile


MISSING_VALUES = {"", "NA", "NULL", "NONE"}


def is_missing(series):
    return series.astype(str).str.strip().str.upper().isin(MISSING_VALUES)


def run_audit():
    os.makedirs("outputs", exist_ok=True)

    raw = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    results = []

    def add(check, value):
        results.append({"check": check, "value": int(value)})

    # 1. Total rows
    add("rows", len(raw))

    # 2. Exact duplicate rows
    add("exact_duplicate_rows", raw.duplicated().sum())

    # 3. Duplicate subscriber IDs after removing exact duplicates
    without_exact = raw.drop_duplicates()
    add(
        "key_duplicate_rows_after_exact",
        without_exact.duplicated(subset=["subscriber_id"]).sum()
    )

    # 4–7. Missing values
    add("missing_tenure_months", is_missing(raw["tenure_months"]).sum())
    add(
        "missing_monthly_charges_inr",
        is_missing(raw["monthly_charges_inr"]).sum()
    )
    add(
        "missing_support_calls_30d",
        is_missing(raw["support_calls_30d"]).sum()
    )
    add("missing_plan_id", is_missing(raw["plan_id"]).sum())

    # 8–9. Distinct raw values (spaces and case are preserved)
    add("contract_distinct_raw", raw["contract"].nunique())
    add("city_distinct_raw", raw["city"].nunique())

    # Numeric conversions for audit checks
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    billed = pd.to_numeric(raw["total_billed_inr"], errors="coerce")

    # 10. Tenure outside 1–72
    add(
        "tenure_out_of_range",
        ((tenure < 1) | (tenure > 72)).sum()
    )

    # 11. Monthly charges not positive
    add("monthly_charges_not_positive", (charges <= 0).sum())

    # 12. Billing mismatch, only on valid tenure and positive charges
    valid_billing = (
        tenure.between(1, 72)
        & (charges > 0)
        & billed.notna()
    )

    billing_mismatch = (
        billed[valid_billing]
        != tenure[valid_billing] * charges[valid_billing]
    )

    add("billing_total_mismatch", billing_mismatch.sum())

    # 13. Unparseable signup dates
    parsed_dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    add("unparseable_signup_date", parsed_dates.isna().sum())

    # 14. Non-empty plan IDs absent from plans.csv
    known_plans = set(plans["plan_id"].astype(str))
    nonempty_plan = ~is_missing(raw["plan_id"])

    unknown_plan = (
        nonempty_plan
        & ~raw["plan_id"].isin(known_plans)
    )

    add("unknown_plan_id", unknown_plan.sum())

    report = pd.DataFrame(results, columns=["check", "value"])
    report.to_csv("outputs/audit_report.csv", index=False)

    print(report.to_string(index=False))


def run_raw_validation():
    raw = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    violation_counts = Counter()
    rows_with_violations = 0

    for record in raw.to_dict(orient="records"):
        violations = validate_record(record, SCHEMA)

        if violations:
            rows_with_violations += 1

        for field, rule in violations:
            violation_counts[(field, rule)] += 1

    results = []

    for (field, rule), count in sorted(violation_counts.items()):
        results.append({
            "stage": "raw",
            "field": field,
            "rule": rule,
            "violations": count
        })

    results.append({
        "stage": "raw",
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })

    report = pd.DataFrame(
        results,
        columns=["stage", "field", "rule", "violations"]
    )

    report.to_csv("outputs/validation_report.csv", index=False)

    print("\nRaw validation summary:")
    print(report.to_string(index=False))


SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d",
    "autopay", "signup_date", "cancellation_reason",
    "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"
]


def read_and_normalise_raw():
    df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    ).copy()

    for col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    return df


def clean_subscriber_records(raw):
    df = raw.copy()

    # Convert placeholders to missing values, except cancellation_reason.
    for col in df.columns:
        if col == "cancellation_reason":
            continue

        mask = df[col].str.upper().isin(MISSING_VALUES)
        df.loc[mask, col] = pd.NA

    # Normalise text fields.
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (
        df["contract"].str.lower().str.replace(" ", "-", regex=False)
    )
    df["contract"] = df["contract"].replace(
        {"mnth-to-month": "month-to-month"}
    )
    df["city"] = df["city"].str.title()

    # Drop exact duplicates, keeping the first.
    before_exact = len(df)
    df = df.drop_duplicates().copy()
    exact_duplicates_dropped = before_exact - len(df)

    # Keep the latest last_updated for duplicate subscriber IDs.
    # Stable sorting preserves file order for ties.
    df["_file_order"] = range(len(df))
    df = df.sort_values(
        ["last_updated", "_file_order"],
        kind="stable"
    )
    before_key = len(df)
    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    ).copy()
    stale_key_duplicates_dropped = before_key - len(df)
    df = df.drop(columns=["_file_order"])

    # Reject missing and unknown plan IDs.
    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )
    known_plans = set(plans["plan_id"])

    rejected = []

    for _, row in df.iterrows():
        plan_id = row["plan_id"]

        if pd.isna(plan_id) or str(plan_id).strip() == "":
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "missing_plan_id"
            })
        elif plan_id not in known_plans:
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "unknown_plan_id"
            })

    valid_plan = df["plan_id"].isin(known_plans)
    df = df.loc[valid_plan].copy()

    # Numeric conversion.
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Invalid tenure and non-positive charges become missing.
    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = float("nan")

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = float("nan")

    # Record which values require imputation.
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr"].isna()
    )
    df["support_calls_30d_imputed"] = (
        df["support_calls_30d"].isna()
    )

    # Impute tenure and support calls using global medians.
    df["tenure_months"] = df["tenure_months"].fillna(
        df["tenure_months"].median()
    )

    df["support_calls_30d"] = df["support_calls_30d"].fillna(
        df["support_calls_30d"].median()
    )

    # Impute monthly charges using the median within each plan.
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform(
        "median"
    )
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        plan_medians
    )

    # Parse signup dates.
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df["signup_date"] = df["signup_date"].fillna("")

    # Billing mismatch only when neither relevant value was imputed.
    valid_billing = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )

    df["billing_mismatch"] = False
    df.loc[valid_billing, "billing_mismatch"] = (
        df.loc[valid_billing, "total_billed_inr"]
        != (
            df.loc[valid_billing, "tenure_months"]
            * df.loc[valid_billing, "monthly_charges_inr"]
        )
    )

    # Convert required integer columns.
    for col in [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]:
        df[col] = df[col].astype(int)

    # Sort and retain exactly the specified columns.
    df = (
        df.sort_values("subscriber_id")
        .reset_index(drop=True)
    )
    df = df[SUBSCRIBER_COLUMNS]

    stats = {
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(
            df["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            df["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(
            df["signup_date_invalid"].sum()
        ),
        "subscribers_out": len(df)
    }

    return df, rejected, stats


def run_subscriber_cleaning():
    raw = read_and_normalise_raw()

    clean, rejected, stats = clean_subscriber_records(raw)

    os.makedirs("data/clean", exist_ok=True)
    clean.to_csv("data/clean/subscribers.csv", index=False)

    print("\nSubscriber cleaning results:")
    print(json.dumps(stats, indent=4))
    print("\nClean subscriber shape:", clean.shape)
    print("Rejected subscriber rows:", len(rejected))
    return clean, rejected, stats

    

TICKET_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def clean_tickets(clean_subscriber_ids):
    rows, _ = fetch_all(
        MockTicketAPI(),
        per_page=50,
        sleep=lambda seconds: None
    )

    tickets = pd.DataFrame(rows, columns=TICKET_COLUMNS)

    # Identify tickets belonging to rejected subscribers.
    orphan_mask = ~tickets["subscriber_id"].isin(clean_subscriber_ids)

    rejected = []

    for _, row in tickets.loc[orphan_mask].iterrows():
        rejected.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        })

    # Keep tickets belonging to clean subscribers.
    tickets = tickets.loc[~orphan_mask].copy()

    # Parse created_at and write it in ISO format.
    parsed_dates = pd.to_datetime(
        tickets["created_at"],
        errors="raise"
    )

    tickets["created_at"] = parsed_dates.dt.strftime(
        "%Y-%m-%dT%H:%M:%S"
    )

    # Keep open tickets' resolution_hours empty.
    tickets["resolution_hours"] = tickets[
        "resolution_hours"
    ].apply(
        lambda value: "" if pd.isna(value) else value
    )

    # Sort by ticket_id and retain the specified column order.
    tickets = (
        tickets.sort_values("ticket_id")
        .reset_index(drop=True)
    )

    tickets = tickets[TICKET_COLUMNS]

    tickets.to_csv(
        "data/clean/tickets.csv",
        index=False
    )

    return tickets, rejected


def clean_monthly_usage(clean_subscriber_ids):
    usage = pd.read_csv(
        "data/monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    # Identify usage records belonging to rejected subscribers.
    orphan_mask = ~usage["subscriber_id"].isin(
        clean_subscriber_ids
    )

    rejected = []

    for _, row in usage.loc[orphan_mask].iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                str(row["subscriber_id"]) + "|" + str(row["month"])
            ),
            "reason": "orphan_subscriber"
        })

    # Keep only records belonging to clean subscribers.
    usage = usage.loc[~orphan_mask].copy()

    usage = (
        usage.sort_values(["subscriber_id", "month"])
        .reset_index(drop=True)
    )

    usage.to_csv(
        "data/clean/monthly_usage.csv",
        index=False
    )

    return usage, rejected


def run_other_source_cleaning():
    # Read the already-cleaned subscriber table.
    subscribers = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    clean_subscriber_ids = set(
        subscribers["subscriber_id"]
    )

    tickets, rejected_tickets = clean_tickets(
        clean_subscriber_ids
    )

    usage, rejected_usage = clean_monthly_usage(
        clean_subscriber_ids
    )

    # Recreate subscriber rejection records.
    _, rejected_subscribers, _ = clean_subscriber_records(
        read_and_normalise_raw()
    )

    rejected_rows = (
        rejected_subscribers
        + rejected_tickets
        + rejected_usage
    )

    rejected_df = pd.DataFrame(
        rejected_rows,
        columns=["entity", "record_id", "reason"]
    )

    rejected_df.to_csv(
        "outputs/rejected_rows.csv",
        index=False
    )

    print("\nOther source cleaning results:")
    print("Tickets out:", len(tickets))
    print("Rejected tickets:", len(rejected_tickets))
    print("Monthly usage rows out:", len(usage))
    print("Rejected usage rows:", len(rejected_usage))
    print("Total rejected rows:", len(rejected_df))
    return {
        "tickets_out": len(tickets),
        "rejected_tickets": len(rejected_tickets),
        "usage_rows_out": len(usage),
        "rejected_usage_rows": len(rejected_usage),
    }


def run_clean_validation():
    clean = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    violation_counts = Counter()
    rows_with_violations = 0

    for record in clean.to_dict(orient="records"):
        violations = validate_record(record, SCHEMA)

        if violations:
            rows_with_violations += 1

        for field, rule in violations:
            violation_counts[(field, rule)] += 1

    results = []

    for (field, rule), count in sorted(violation_counts.items()):
        results.append({
            "stage": "clean",
            "field": field,
            "rule": rule,
            "violations": count
        })

    results.append({
        "stage": "clean",
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })

    clean_report = pd.DataFrame(
        results,
        columns=["stage", "field", "rule", "violations"]
    )

    raw_report = pd.read_csv(
        "outputs/validation_report.csv"
    )

    raw_report = raw_report[raw_report["stage"] == "raw"]

    final_report = pd.concat(
        [raw_report, clean_report],
        ignore_index=True
    )

    final_report.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    print("\nClean validation summary:")
    print(clean_report.to_string(index=False))

    return rows_with_violations


def run_full_cleaning():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    # Raw audit and validation are performed once.
    run_audit()
    run_raw_validation()

    hashes = []
    subscriber_stats = None
    other_stats = None

    # Run the complete cleaning pipeline twice.
    for run_number in range(2):
        print(f"\n========== CLEANING RUN {run_number + 1} ==========")

        clean, rejected, subscriber_stats = run_subscriber_cleaning()

        other_stats = run_other_source_cleaning()

        # Hash the actual subscribers CSV file.
        with open(
            "data/clean/subscribers.csv",
            "rb"
        ) as file:
            file_hash = hashlib.sha256(
                file.read()
            ).hexdigest()

        hashes.append(file_hash)

        print("SHA-256:", file_hash)

    # Validate the final clean subscriber file.
    clean_violations = run_clean_validation()

    # Combine the results into the required clean log.
    clean_log = {
        "exact_duplicates_dropped":
            subscriber_stats["exact_duplicates_dropped"],

        "stale_key_duplicates_dropped":
            subscriber_stats["stale_key_duplicates_dropped"],

        "rejected_subscribers":
            subscriber_stats["rejected_subscribers"],

        "imputed_tenure_months":
            subscriber_stats["imputed_tenure_months"],

        "imputed_monthly_charges_inr":
            subscriber_stats["imputed_monthly_charges_inr"],

        "imputed_support_calls_30d":
            subscriber_stats["imputed_support_calls_30d"],

        "billing_mismatch_flagged":
            subscriber_stats["billing_mismatch_flagged"],

        "signup_date_invalid_flagged":
            subscriber_stats["signup_date_invalid_flagged"],

        "subscribers_out":
            subscriber_stats["subscribers_out"],

        "tickets_out":
            other_stats["tickets_out"],

        "usage_rows_out":
            other_stats["usage_rows_out"],

        "rejected_tickets":
            other_stats["rejected_tickets"],

        "rejected_usage_rows":
            other_stats["rejected_usage_rows"],

        "sha256_run1": hashes[0],
        "sha256_run2": hashes[1]
    }

    with open(
        "outputs/clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(clean_log, file, indent=4)

    print("\n========== FINAL CLEANING LOG ==========")
    print(json.dumps(clean_log, indent=4))

    print("\nClean validation violations:", clean_violations)

    if hashes[0] == hashes[1]:
        print("REPEATABILITY CHECK: PASSED")
    else:
        print("REPEATABILITY CHECK: FAILED")


def run_imputation_experiment():
    # Read the cleaned subscriber data.
    df = pd.read_csv("data/clean/subscribers.csv")

    # Use only subscribers whose original monthly charges
    # were neither missing nor invalid.
    valid = df.loc[
        ~df["monthly_charges_inr_imputed"].astype(bool)
    ].copy()

    # Ensure subscriber_id order.
    valid = valid.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)

    # Save the actual charges before hiding them.
    actual = valid["monthly_charges_inr"].copy()

    # Select 200 records using the required random seed.
    rng = random.Random(7)
    selected_indices = rng.sample(
        range(len(valid)),
        200
    )

    # Separate hidden records from the remaining records.
    training = valid.drop(index=selected_indices).copy()

    hidden = valid.iloc[selected_indices].copy()
    actual_hidden = actual.iloc[selected_indices]

    # Calculate the three imputation strategies.
    global_mean = training["monthly_charges_inr"].mean()

    global_median = training["monthly_charges_inr"].median()

    plan_medians = training.groupby(
        "plan_id"
    )["monthly_charges_inr"].median()

    plan_predictions = hidden["plan_id"].map(
        plan_medians
    )

    # Calculate mean absolute error for each strategy.
    results = [
        {
            "strategy": "global_mean",
            "mae_inr": abs(
                actual_hidden - global_mean
            ).mean()
        },
        {
            "strategy": "global_median",
            "mae_inr": abs(
                actual_hidden - global_median
            ).mean()
        },
        {
            "strategy": "plan_median",
            "mae_inr": abs(
                actual_hidden - plan_predictions
            ).mean()
        }
    ]

    result_df = pd.DataFrame(
        results,
        columns=["strategy", "mae_inr"]
    )

    result_df.to_csv(
        "outputs/imputation_experiment.csv",
        index=False
    )

    print("\nImputation experiment results:")
    print(result_df.to_string(index=False))

    return result_df

if __name__ == "__main__":
    run_full_cleaning()
    run_imputation_experiment()