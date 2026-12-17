import json
import pandas as pd
from pathlib import Path

from contract import build_prompt, parse, check
from mock_llm import mock_extract


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def extract(ticket_id, text, max_attempts=2):

    feedback = ""
    last_failure = "parse"

    for attempt in range(1, max_attempts + 1):

        prompt = build_prompt(text, feedback)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)

        except ValueError:
            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                "the response was not a valid JSON object. "
                "Return valid JSON only."
            )
            continue

        problems = check(result)

        if problems:
            last_failure = "validation"
            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
                + ". Correct these problems and return valid JSON only."
            )
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"]
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": ""
    }

def load_tickets():
    tickets = pd.read_csv("data/clean/tickets.csv")

    tickets = tickets.sort_values("ticket_id").head(300).copy()

    tickets["clean_text"] = tickets["text"].fillna("").apply(
        lambda text: " ".join(str(text).replace("!", "").split())
    )

    return tickets


def run_extraction(max_attempts):
    tickets = load_tickets()
    results = []

    for _, row in tickets.iterrows():
        result = extract(
            row["ticket_id"],
            row["clean_text"],
            max_attempts
        )
        results.append(result)

    return results

def measure_extraction(max_attempts):
    tickets = load_tickets()

    total_calls = 0
    total_prompt_chars = 0
    accepted = 0
    rejected = 0

    for _, row in tickets.iterrows():
        ticket_id = row["ticket_id"]
        text = row["clean_text"]

        feedback = ""

        for attempt in range(1, max_attempts + 1):
            prompt = build_prompt(text, feedback)
            total_prompt_chars += len(prompt)
            total_calls += 1

            raw = mock_extract(prompt, ticket_id, attempt)

            try:
                result = parse(raw)
            except ValueError:
                feedback = (
                    "Your previous response was invalid: "
                    "the response was not a valid JSON object. "
                    "Return valid JSON only."
                )
                continue

            problems = check(result)

            if problems:
                feedback = (
                    "Your previous response was invalid: "
                    + "; ".join(problems)
                    + ". Correct these problems and return valid JSON only."
                )
                continue

            accepted += 1
            break

        else:
            rejected += 1

    return {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_calls / len(tickets),
        "prompt_chars": total_prompt_chars
    }

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Compare 1, 2 and 3 attempts
    tradeoff_results = []

    for attempts in [1, 2, 3]:
        result = measure_extraction(attempts)
        tradeoff_results.append(result)
        print(result)

    tradeoff_df = pd.DataFrame(tradeoff_results)
    tradeoff_df.to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        index=False
    )

    # Save detailed results for max_attempts = 2
    detailed_results = run_extraction(2)

    results_df = pd.DataFrame(detailed_results)
    results_df.to_csv(
        OUTPUT_DIR / "extraction_results.csv",
        index=False
    )

    print("\nDetailed extraction results:")
    print(results_df["status"].value_counts())

def save_prompt_cleaning():
    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets = tickets.sort_values("ticket_id").head(300)

    chars_before = int(tickets["text"].fillna("").astype(str).str.len().sum())

    cleaned = tickets["text"].fillna("").astype(str).apply(
        lambda text: " ".join(text.replace("!", "").split())
    )

    chars_after = int(cleaned.str.len().sum())

    reduction_pct = (
        (chars_before - chars_after) / chars_before
    ) * 100

    result = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2)
    }

    with open(OUTPUT_DIR / "prompt_cleaning.json", "w") as file:
        json.dump(result, file, indent=4)

    print("\nPrompt cleaning:", result)


def save_extraction_quality():
    tickets = load_tickets()
    results = pd.read_csv(OUTPUT_DIR / "extraction_results.csv")

    merged = results.merge(
        tickets[["ticket_id", "category"]],
        on="ticket_id",
        how="left"
    )

    category_mapping = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    accepted_rows = merged[merged["status"] == "accepted"].copy()

    accepted_rows["expected_issue_type"] = (
        accepted_rows["category"].map(category_mapping)
    )

    agreement = (
        accepted_rows["issue_type"]
        == accepted_rows["expected_issue_type"]
    ).mean()

    result = {
        "accepted": len(accepted_rows),
        "issue_type_agreement": round(float(agreement), 4)
    }

    with open(OUTPUT_DIR / "extraction_quality.json", "w") as file:
        json.dump(result, file, indent=4)

    print("\nExtraction quality:", result)

save_prompt_cleaning()
save_extraction_quality()
if __name__ == "__main__":
    main()

