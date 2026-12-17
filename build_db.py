
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLEAN = DATA / "clean"
OUTPUTS = ROOT / "outputs"
DB_PATH = DATA / "care.db"
SCHEMA_PATH = ROOT / "schema.sql"


def as_int(value):
    """Convert Yes/No and boolean-like values into SQLite integers."""
    if value is None or value == "":
        return None

    text = str(value).strip().lower()

    if text in ("yes", "true", "1"):
        return 1
    if text in ("no", "false", "0"):
        return 0

    return int(float(value))


def clean_value(value):
    """Convert missing values and empty strings to SQL NULL."""
    if pd.isna(value) or value == "":
        return None
    return value


def load_csv(connection, filename, table, columns, conversions=None):
    """Load selected CSV columns into a database table."""

    # Cleaned files are stored in data/clean.
    # Plans and agents are stored directly in data.
    if table in ("subscribers", "tickets", "monthly_usage"):
        file_path = CLEAN / filename
    else:
        file_path = DATA / filename

    frame = pd.read_csv(file_path, keep_default_na=False)
    conversions = conversions or {}

    rows = []

    for _, record in frame.iterrows():
        row = []

        for column in columns:
            value = clean_value(record[column])

            if column in conversions and value is not None:
                value = conversions[column](value)

            row.append(value)

        rows.append(tuple(row))

    placeholders = ", ".join(["?"] * len(columns))
    column_names = ", ".join(columns)

    connection.executemany(
        f"INSERT INTO {table} ({column_names}) VALUES ({placeholders})",
        rows
    )

    print(f"Loaded {len(rows)} rows into {table}")


def insert_subscriber(
    connection,
    subscriber_id,
    name="Test User",
    phone="9999999999",
    plan_id="P01",
    support_calls=0,
    include_defaults=True
):
    """Helper function for inserting a test subscriber."""

    columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "autopay",
        "retention_offer_declined",
        "churned"
    ]

    values = [
        subscriber_id,
        name,
        phone,
        "Delhi",
        plan_id,
        "month-to-month",
        12,
        799.0,
        1,
        0,
        0
    ]

    if not include_defaults:
        columns.insert(8, "support_calls_30d")
        values.insert(8, support_calls)

    placeholders = ", ".join(["?"] * len(columns))
    column_names = ", ".join(columns)

    connection.execute(
        f"INSERT INTO subscribers ({column_names}) VALUES ({placeholders})",
        values
    )


def run_constraint_tests(connection):
    """Test database constraints and default values."""

    results = []

    def test_insert(test_name, operation):
        try:
            operation()

            results.append({
                "test": test_name,
                "raised": False,
                "message": "No error"
            })

        except sqlite3.IntegrityError as error:
            results.append({
                "test": test_name,
                "raised": True,
                "message": str(error)
            })

        finally:
            connection.rollback()

    # 1. Foreign key violation: unknown plan.
    test_insert(
        "fk_unknown_plan",
        lambda: insert_subscriber(
            connection,
            "TEST_FK_PLAN",
            plan_id="P99"
        )
    )

    # 2. Primary key violation: duplicate subscriber ID.
    test_insert(
        "pk_duplicate",
        lambda: insert_subscriber(
            connection,
            "S0001",
            phone="9999999991"
        )
    )

    # 3. Unique constraint violation: duplicate phone.
    existing_phone = connection.execute(
        "SELECT phone FROM subscribers LIMIT 1"
    ).fetchone()[0]

    test_insert(
        "unique_phone",
        lambda: insert_subscriber(
            connection,
            "TEST_UNIQUE_PHONE",
            phone=existing_phone
        )
    )

    # 4. NOT NULL violation: missing subscriber name.
    test_insert(
        "not_null_name",
        lambda: insert_subscriber(
            connection,
            "TEST_NULL_NAME",
            name=None
        )
    )

    # 5. Foreign key violation: unknown subscriber in ticket.
    def invalid_ticket():
        connection.execute(
            """
            INSERT INTO tickets (
                ticket_id,
                subscriber_id,
                created_at,
                category,
                channel,
                priority,
                city,
                agent_id,
                resolution_hours,
                text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "TEST_TICKET",
                "S9999",
                "2026-01-01",
                "Billing",
                "App",
                "High",
                "Delhi",
                "A01",
                2.0,
                "Test ticket"
            )
        )

    test_insert("fk_unknown_subscriber", invalid_ticket)

    # 6. Test DEFAULT values for country and support_calls_30d.
    try:
        insert_subscriber(
            connection,
            "TEST_DEFAULTS",
            phone="9999999992",
            include_defaults=True
        )

        country, support_calls = connection.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            ("TEST_DEFAULTS",)
        ).fetchone()

        results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={country};"
                f"support_calls_30d={support_calls}"
            )
        })

    except sqlite3.IntegrityError as error:
        results.append({
            "test": "defaults",
            "raised": True,
            "message": str(error)
        })

    finally:
        connection.rollback()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUTS / "constraint_tests.csv",
        index=False
    )

    print("\nConstraint test results:")
    print(results_df.to_string(index=False))


def main():
    OUTPUTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)

    # Rebuild the database from scratch.
    if DB_PATH.exists():
        DB_PATH.unlink()

    connection = sqlite3.connect(DB_PATH)

    # Enable foreign key checking for this connection.
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        # Create database tables using schema.sql.
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        connection.executescript(schema)

        # Load parent tables before child tables.

        load_csv(
            connection,
            "plans.csv",
            "plans",
            [
                "plan_id",
                "plan_name",
                "line",
                "monthly_price_inr",
                "data_cap_gb"
            ]
        )

        load_csv(
            connection,
            "agents.csv",
            "agents",
            [
                "agent_id",
                "agent_name",
                "city",
                "hours_before",
                "hours_after"
            ]
        )

        load_csv(
            connection,
            "subscribers.csv",
            "subscribers",
            [
                "subscriber_id",
                "name",
                "phone",
                "city",
                "plan_id",
                "contract",
                "tenure_months",
                "monthly_charges_inr",
                "support_calls_30d",
                "autopay",
                "signup_date",
                "cancellation_reason",
                "retention_offer_declined",
                "churned"
            ],
            conversions={
                "autopay": as_int,
                "retention_offer_declined": as_int,
                "churned": as_int
            }
        )

        load_csv(
            connection,
            "tickets.csv",
            "tickets",
            [
                "ticket_id",
                "subscriber_id",
                "created_at",
                "category",
                "channel",
                "priority",
                "city",
                "agent_id",
                "resolution_hours",
                "text"
            ]
        )

        load_csv(
            connection,
            "monthly_usage.csv",
            "monthly_usage",
            [
                "subscriber_id",
                "month",
                "data_gb"
            ]
        )

        connection.commit()

        # Generate row counts for all five tables.
        tables = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage"
        ]

        counts = []

        for table in tables:
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            counts.append({
                "table": table,
                "rows": count
            })

        counts_df = pd.DataFrame(counts)

        counts_df.to_csv(
            OUTPUTS / "db_counts.csv",
            index=False
        )

        print("\nDatabase row counts:")
        print(counts_df.to_string(index=False))

        # Run constraint tests.
        run_constraint_tests(connection)

    finally:
        connection.close()


if __name__ == "__main__":
    main()
