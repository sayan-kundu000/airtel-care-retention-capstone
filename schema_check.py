"""Part A, Task 4: Schema definition and strict record validation."""
import csv
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(val):
    """Parse an integer safely without crashing on bad strings."""
    try:
        return True, int(str(val).strip())
    except (ValueError, TypeError):
        return False, None


def safe_float(val):
    """Parse a float safely without crashing on bad strings."""
    try:
        return True, float(str(val).strip())
    except (ValueError, TypeError):
        return False, None


def _is_missing(val):
    if val is None:
        return True
    return str(val).strip() in MISSING_TOKENS


def validate_record(record, schema):
    """Validate one record dict against schema without normalising values."""
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)
        if _is_missing(raw_val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type", "str")
        if expected_type == "int":
            ok, parsed = safe_int(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            ok, parsed = safe_float(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        else:
            parsed = str(raw_val)

        if "min" in rules and parsed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and parsed not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def run_validation_stage(records, stage_name):
    """Run validate_record across all rows and return (pair_counts, rows_with_any)."""
    counts = Counter()
    rows_with_any = 0
    for rec in records:
        errs = validate_record(rec, SCHEMA)
        if errs:
            rows_with_any += 1
            for field, rule in errs:
                counts[(field, rule)] += 1
    rows = []
    for (field, rule), n in sorted(counts.items()):
        rows.append({"stage": stage_name, "field": field, "rule": rule, "violations": n})
    rows.append({"stage": stage_name, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return rows


def main():
    os.makedirs("outputs", exist_ok=True)
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    report_rows = run_validation_stage(raw_df.to_dict(orient="records"), "raw")

    clean_path = "data/clean/subscribers.csv"
    if os.path.exists(clean_path):
        clean_df = pd.read_csv(clean_path, dtype=str, keep_default_na=False)
        report_rows.extend(run_validation_stage(clean_df.to_dict(orient="records"), "clean"))

    with open("outputs/validation_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        writer.writeheader()
        writer.writerows(report_rows)
    print("Validation report written:", len(report_rows), "rows")


if __name__ == "__main__":
    main()
