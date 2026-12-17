import re
import os
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


# Create outputs folder if it does not exist
os.makedirs("outputs", exist_ok=True)


# Load clean data
subscribers = pd.read_csv("data/clean/subscribers.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
usage = pd.read_csv("data/clean/monthly_usage.csv")
plans = pd.read_csv("data/plans.csv")


# Connect to SQLite database
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")


# Load SQL query results
sql_results = {}

query_names = [
    "q01_filter",
    "q02_plan_summary",
    "q03_plan_leftjoin",
    "q05_set_operations",
    "q07_top_per_city",
    "q08_usage_trend",
]

for name in query_names:
    sql_results[name] = pd.read_csv(
        f"outputs/sql_{name}.csv"
    )

# ---------------- Q02: Plan summary ----------------

q02_pandas = (
    subscribers
    .groupby("plan_id")
    .agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda x: x.sum() * 100 / x.count())
    )
    .reset_index()
    .sort_values("plan_id")
)

q02_pandas["avg_charges_inr"] = q02_pandas["avg_charges_inr"].round(2)
q02_pandas["churn_rate_pct"] = q02_pandas["churn_rate_pct"].round(2)


# ---------------- Q03: Include unused plans ----------------

q03_pandas = (
    plans[["plan_id", "plan_name"]]
    .merge(
        subscribers.groupby("plan_id").size().reset_index(name="subscribers"),
        on="plan_id",
        how="left"
    )
)

q03_pandas["subscribers"] = q03_pandas["subscribers"].fillna(0).astype(int)
q03_pandas = q03_pandas.sort_values("plan_id")


# ---------------- Q05: Set operations ----------------

billing = set(
    tickets.loc[tickets["category"] == "billing", "subscriber_id"]
)

router = set(
    tickets.loc[tickets["category"] == "router", "subscriber_id"]
)

q05_pandas = pd.DataFrame([{
    "n_union_all": len(billing) + len(router),
    "n_union": len(billing | router),
    "n_intersect": len(billing & router),
    "n_billing_only": len(billing - router)
}])

# ---------------- Q07: Top 3 subscribers per city ----------------

q07_pandas = subscribers[
    ["city", "subscriber_id", "monthly_charges_inr"]
].copy()

# Sort charges in descending order within each city
q07_pandas = q07_pandas.sort_values(
    ["city", "monthly_charges_inr", "subscriber_id"],
    ascending=[True, False, True]
)

# ROW_NUMBER: unique sequential rank
q07_pandas["row_num"] = (
    q07_pandas.groupby("city").cumcount() + 1
)

# RANK: tied values receive the same rank, with gaps
q07_pandas["rnk"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .rank(method="min", ascending=False)
    .astype(int)
)

# DENSE_RANK: tied values receive the same rank, without gaps
q07_pandas["dense_rnk"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .rank(method="dense", ascending=False)
    .astype(int)
)

# Average charges within each city
q07_pandas["city_avg_charges_inr"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .transform("mean")
    .round(2)
)

# Keep only the top three subscribers per city
q07_pandas = q07_pandas[
    q07_pandas["row_num"] <= 3
]

q07_pandas = q07_pandas.sort_values(
    ["city", "row_num"]
).reset_index(drop=True)

# ---------------- Q08: Monthly usage trend ----------------

# Sort usage records by subscriber and month
usage_sorted = usage.sort_values(
    ["subscriber_id", "month"]
).copy()

# Previous month's usage using shift()
usage_sorted["usage_sep_gb"] = (
    usage_sorted.groupby("subscriber_id")["data_gb"].shift(1)
)

# Three-month moving average using rolling()
usage_sorted["usage_3m_avg_gb"] = (
    usage_sorted.groupby("subscriber_id")["data_gb"]
    .transform(lambda x: x.rolling(window=3, min_periods=1).mean())
)

# Keep October 2026 records
q08_pandas = usage_sorted[
    usage_sorted["month"] == "2026-10"
].copy()

q08_pandas = q08_pandas.rename(
    columns={"data_gb": "usage_oct_gb"}
)

# Percentage change from September to October
q08_pandas["usage_change_pct"] = (
    (q08_pandas["usage_oct_gb"] - q08_pandas["usage_sep_gb"])
    * 100 / q08_pandas["usage_sep_gb"]
)

# Round the two required columns
q08_pandas["usage_change_pct"] = (
    q08_pandas["usage_change_pct"].round(2)
)

q08_pandas["usage_3m_avg_gb"] = (
    q08_pandas["usage_3m_avg_gb"].round(2)
)

q08_pandas = q08_pandas[
    [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb"
    ]
].sort_values("subscriber_id").reset_index(drop=True)


# ---------------- Q07: DuckDB calculation ----------------

q07_duckdb = duckdb.sql("""
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        ROUND(
            AVG(monthly_charges_inr) OVER (PARTITION BY city),
            2
        ) AS city_avg_charges_inr

    FROM subscribers
    WHERE TRUE

    QUALIFY row_num <= 3

    ORDER BY city, row_num
""").df()

# ---------------- Comparison helper ----------------

def compare_dataframes(sql_df, other_df):
    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    if list(sql_df.columns) != list(other_df.columns):
        return False

    if len(sql_df) != len(other_df):
        return False

    for column in sql_df.columns:
        if pd.api.types.is_numeric_dtype(sql_df[column]):
            a = pd.to_numeric(sql_df[column], errors="coerce")
            b = pd.to_numeric(other_df[column], errors="coerce")

            if not np.allclose(
                a,
                b,
                atol=0.01 + 1e-9,
                rtol=0,
                equal_nan=True
            ):
                return False

        else:
            a = sql_df[column].fillna("<NULL>").astype(str)
            b = other_df[column].fillna("<NULL>").astype(str)

            if not a.equals(b):
                return False

    return True

# ---------------- Save reconciliation results ----------------

reconciliation_rows = [
    ("q02_plan_summary", "pandas", sql_results["q02_plan_summary"], q02_pandas),
    ("q03_plan_leftjoin", "pandas", sql_results["q03_plan_leftjoin"], q03_pandas),
    ("q05_set_operations", "pandas", sql_results["q05_set_operations"], q05_pandas),
    ("q07_top_per_city", "pandas", sql_results["q07_top_per_city"], q07_pandas),
    ("q08_usage_trend", "pandas", sql_results["q08_usage_trend"], q08_pandas),
    ("q07_top_per_city", "duckdb", sql_results["q07_top_per_city"], q07_duckdb),
]

results = []

for query, engine, sql_df, other_df in reconciliation_rows:
    results.append({
        "query": query,
        "engine": engine,
        "rows_sql": len(sql_df),
        "rows_other": len(other_df),
        "match": compare_dataframes(sql_df, other_df)
    })

reconciliation_df = pd.DataFrame(results)

reconciliation_df.to_csv(
    "outputs/sql_pandas_reconciliation.csv",
    index=False
)


# ---------------- Q01 without LIMIT and OFFSET ----------------

q01_unpaged = subscribers[
    subscribers["city"].isin(["Delhi", "Pune"])
    & subscribers["monthly_charges_inr"].between(600, 900)
    & subscribers["name"].str.startswith("A", na=False)
]

q01_count = len(q01_unpaged)

with open("outputs/q01_unpaged_rows.txt", "w") as file:
    file.write(str(q01_count))


# ---------------- Engine comparison timings ----------------

# Read the original named SQL queries
query_text = open("queries.sql", encoding="utf-8").read()

parts = re.split(
    r"^-- name: (\w+)\s*$",
    query_text,
    flags=re.M
)

sql_queries = {
    name: sql.strip().rstrip(";")
    for name, sql in zip(parts[1::2], parts[2::2])
}


def calculate_q07_pandas():
    df = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    df["row_num"] = df.groupby("city").cumcount() + 1

    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
    )

    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    )

    return df[df["row_num"] <= 3]


def calculate_q08_pandas():
    df = usage.sort_values(
        ["subscriber_id", "month"]
    ).copy()

    df["usage_sep_gb"] = (
        df.groupby("subscriber_id")["data_gb"].shift(1)
    )

    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )

    df = df[df["month"] == "2026-10"].copy()

    df["usage_change_pct"] = (
        (df["data_gb"] - df["usage_sep_gb"])
        * 100 / df["usage_sep_gb"]
    )

    return df


def measure(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


timing_rows = []

for query in ["q07_top_per_city", "q08_usage_trend"]:

    # SQLite timing
    start = time.perf_counter()
    con.execute(sql_queries[query]).fetchall()
    sqlite_seconds = time.perf_counter() - start

    timing_rows.append({
        "engine": "SQLite",
        "query": query,
        "seconds": sqlite_seconds
    })

    # Pandas timing
    pandas_function = (
        calculate_q07_pandas
        if query == "q07_top_per_city"
        else calculate_q08_pandas
    )

    timing_rows.append({
        "engine": "pandas",
        "query": query,
        "seconds": measure(pandas_function)
    })

       # DuckDB timing
    if query == "q07_top_per_city":
        timing_rows.append({
            "engine": "DuckDB",
            "query": query,
            "seconds": measure(
                lambda: duckdb.sql("""
                    SELECT
                        city,
                        subscriber_id,
                        monthly_charges_inr,
                        ROW_NUMBER() OVER (
                            PARTITION BY city
                            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
                        ) AS row_num,
                        RANK() OVER (
                            PARTITION BY city
                            ORDER BY monthly_charges_inr DESC
                        ) AS rnk,
                        DENSE_RANK() OVER (
                            PARTITION BY city
                            ORDER BY monthly_charges_inr DESC
                        ) AS dense_rnk,
                        ROUND(
                            AVG(monthly_charges_inr) OVER (PARTITION BY city), 2
                        ) AS city_avg_charges_inr
                    FROM subscribers
                    QUALIFY row_num <= 3
                """).df()
            )
        })

    else:
        timing_rows.append({
            "engine": "DuckDB",
            "query": query,
            "seconds": measure(
                lambda: duckdb.sql("""
                    WITH usage_calculations AS (
                        SELECT
                            subscriber_id,
                            month,
                            data_gb,
                            LAG(data_gb) OVER (
                                PARTITION BY subscriber_id
                                ORDER BY month
                            ) AS usage_sep_gb,
                            AVG(data_gb) OVER (
                                PARTITION BY subscriber_id
                                ORDER BY month
                                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                            ) AS usage_3m_avg_gb
                        FROM usage
                    )
                    SELECT
                        subscriber_id,
                        data_gb AS usage_oct_gb,
                        usage_sep_gb,
                        ROUND(
                            (data_gb - usage_sep_gb) * 100.0 / usage_sep_gb, 2
                        ) AS usage_change_pct,
                        ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
                    FROM usage_calculations
                    WHERE month = '2026-10'
                    ORDER BY subscriber_id
                """).df()
            )
        })
timing_df = pd.DataFrame(timing_rows)

timing_df.to_csv(
    "outputs/engine_comparison.csv",
    index=False
)
print(timing_df.to_string(index=False))

con.close()