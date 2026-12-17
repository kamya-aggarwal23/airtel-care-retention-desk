import json


CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence explaining the classification"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_text = json.dumps(CONTRACT, indent=4)

    prompt = (
        "Write only valid JSON following this contract.\n"
        f"CONTRACT:\n{contract_text}\n"
    )

    if feedback:
        prompt += feedback.strip() + "\n"

    prompt += f"MESSAGE: {clean_for_prompt(text)}"

    return prompt


def parse(raw):
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("parse") from error

    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")

    return result


def check(result):
    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        expected_type = rule["type"]

        if expected_type == "string":
            valid_type = isinstance(value, str)

        elif expected_type == "boolean":
            valid_type = isinstance(value, bool)

        elif expected_type == ["string", "null"]:
            valid_type = value is None or isinstance(value, str)

        elif expected_type == ["number", "null"]:
            valid_type = (
                value is None
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                )
            )

        else:
            valid_type = False

        if not valid_type:
            problems.append(f"wrong type: {key}")
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"invalid value: {key}")

    return problems