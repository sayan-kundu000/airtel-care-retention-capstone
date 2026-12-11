"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re

import pandas as pd

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    """Return the first matching guard decision in strict priority order."""
    s = "" if text is None else str(text)
    if not s.strip():
        return "empty"
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Sliding-window rate limiter allowing max_calls within (t - window_seconds, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.allowed_timestamps = [t for t in self.allowed_timestamps if cutoff < t <= timestamp]
        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests_df = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    guard_rows = []
    for row in tests_df.itertuples(index=False):
        got = guard(row.text)
        guard_rows.append({
            "test_id": row.test_id,
            "expected": row.expected,
            "got": got,
            "pass": got == row.expected,
        })
    pd.DataFrame(guard_rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate_rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]
    pd.DataFrame(rate_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Part E3 guards completed.")


if __name__ == "__main__":
    main()
