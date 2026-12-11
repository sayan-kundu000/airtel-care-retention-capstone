"""Part A, Task 2: Paginated, rate-limited ticket ingestion against MockTicketAPI."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


def _request_with_retries(api, page, per_page, headers, sleep, stats, max_failures=5):
    """Fetch one page with backoff/Retry-After on 429 and Timeout; fail fast on 400/401."""
    consecutive_failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout as exc:
            stats["timeouts"] += 1
            wait_seconds = 2 ** consecutive_failures
            consecutive_failures += 1
            sleep(wait_seconds)
            stats["simulated_wait_seconds"] += wait_seconds
            if consecutive_failures >= max_failures:
                raise RuntimeError(f"Page {page} timed out {max_failures} times") from exc
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"API error with HTTP status {resp.status_code}")

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            retry_after = resp.headers.get("Retry-After")
            if retry_after is not None:
                wait_seconds = int(retry_after)
            else:
                wait_seconds = 2 ** consecutive_failures
            consecutive_failures += 1
            sleep(wait_seconds)
            stats["simulated_wait_seconds"] += wait_seconds
            if consecutive_failures >= max_failures:
                raise RuntimeError(f"Page {page} rate-limited {max_failures} times")
            continue

        if not resp.ok:
            raise RuntimeError(f"Unexpected HTTP status {resp.status_code}")

        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch all ticket pages, handle retries/auth errors, and deduplicate by ticket_id."""
    if headers is None:
        token = os.environ.get("CARE_API_TOKEN", "demo-key")
        headers = {"Authorization": f"Bearer {token}"}

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    raw_rows = []
    page = 1
    while True:
        batch = _request_with_retries(api, page, per_page, headers, sleep, stats)
        if not batch:
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(batch)
        page += 1

    seen = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    return unique_rows, stats


def check_auth_failure():
    """Verify 401 raises immediately without retrying on a fresh MockTicketAPI instance."""
    probe_api = MockTicketAPI()
    status = None
    try:
        fetch_all(probe_api, per_page=50, sleep=lambda s: None, headers={})
    except RuntimeError as exc:
        if "401" in str(exc):
            status = 401
        elif "400" in str(exc):
            status = 400
    retried = probe_api.calls > 1
    return status, retried


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    auth_status, auth_retried = check_auth_failure()
    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Ingest report written:", stats)


if __name__ == "__main__":
    main()
