"""Part E1, Task 1: Single-source extraction contract used for both prompt generation and reply validation."""
import json

CONTRACT = {
    "reasoning": {
        "kind": "str",
        "rule": "string (one sentence)",
    },
    "customer_name": {
        "kind": "str_or_null",
        "rule": "string or null",
    },
    "product": {
        "kind": "str_or_null",
        "rule": "string or null",
    },
    "issue_type": {
        "kind": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "kind": "enum",
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {
        "kind": "bool",
        "rule": "boolean",
    },
    "amount_inr": {
        "kind": "number_or_null",
        "rule": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text):
    """Collapse repeated whitespace and strip exclamation marks before prompting."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build extraction prompt from CONTRACT; MESSAGE: <text> is always the last line."""
    contract_spec = {field: spec["rule"] for field, spec in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(contract_spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    """Strictly parse a JSON object with no repair."""
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Response must be a JSON object")
    return parsed


def check(result):
    """Validate parsed JSON dict against CONTRACT and return a list of problems."""
    problems = []
    for field, spec in CONTRACT.items():
        if field not in result:
            problems.append(f"missing key '{field}'")
            continue
        val = result[field]
        kind = spec["kind"]
        if kind == "str":
            if not isinstance(val, str):
                problems.append(f"field '{field}' must be a string")
        elif kind == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"field '{field}' must be a string or null")
        elif kind == "enum":
            if not isinstance(val, str) or val not in spec["allowed"]:
                problems.append(f"field '{field}' must be one of {spec['allowed']}")
        elif kind == "bool":
            if not isinstance(val, bool):
                problems.append(f"field '{field}' must be a boolean")
        elif kind == "number_or_null":
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                problems.append(f"field '{field}' must be a number or null")
    return problems
