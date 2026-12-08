"""Tests for pii.py — masking, hashing, sanitisation, and the guarantee
that adding identifiers never changes an analysis outcome.

Run: python test_pii.py   (exit 0 = all pass)
"""
import json
import sys

import pandas as pd

from analysis import compute_metrics
from generate_data import build_base_frame
from pii import (
    IDENTIFIER_COLUMNS,
    add_identifiers,
    audit_no_raw_pii,
    hash_identifier,
    mask_card,
    mask_email,
    mask_phone,
    sanitize_frame,
)

ORIGINAL_COLUMNS = [
    "transaction_id", "timestamp", "merchant", "category", "payment_method",
    "bank", "platform", "amount_inr", "status", "failure_reason", "latency_ms",
]

passed = failed = 0


def check(name, cond):
    global passed, failed
    print(f"  {'OK ' if cond else 'FAIL'} {name}")
    if cond:
        passed += 1
    else:
        failed += 1


def main():
    # 1. Masking formats.
    check("mask_phone shows first 2 + last 2 only", mask_phone("9812345678") == "98******78")
    check("mask_phone never leaks middle digits", "123456" not in mask_phone("9812345678"))
    check("mask_email shows first char only", mask_email("cust12345@synthpay.example") == "c***@synthpay.example")
    check("mask_email never leaks the local part", "cust12345" not in mask_email("cust12345@synthpay.example"))
    check("mask_card shows last 4 only", mask_card("4829") == "**** **** **** 4829")

    # 2. Hashing: deterministic, distinct, irreversible in practice.
    h1 = hash_identifier("CUST-123456")
    check("hash is deterministic", h1 == hash_identifier("CUST-123456"))
    check("hash differs per value", h1 != hash_identifier("CUST-123457"))
    check("hash never contains the raw value", "CUST-123456" not in h1 and len(h1) == 64)

    # 3. Sanitised view: raw identifiers gone, masked values kept.
    df = pd.read_csv("data/transactions.csv")
    safe = sanitize_frame(df)
    check("sanitize drops all raw identifier columns",
          not any(c in safe.columns for c in IDENTIFIER_COLUMNS))
    check("sanitize keeps a hashed join key", "customer_key" in safe.columns)
    check("sanitize keeps masked display columns",
          all(c in safe.columns for c in ("customer_phone_masked", "customer_email_masked", "card_masked")))
    check("masked phone holds no raw phone",
          not any(str(p) in str(m) for p, m in zip(df["customer_phone"], safe["customer_phone_masked"])))
    check("masked email holds no raw email",
          not any(str(e) in str(m) for e, m in zip(df["customer_email"], safe["customer_email_masked"])))

    # 4. Audit: detects raw PII, passes the sanitised view.
    check("audit flags the raw frame", len(audit_no_raw_pii(df)) > 0)
    check("audit passes the sanitised frame", audit_no_raw_pii(safe) == [])
    check("sanitize fails closed on missing identifier columns", _fails_closed())

    # 5. Identifiers are deterministic and never disturb the analysis data.
    base = build_base_frame()
    check("base frame has the 11 original columns", list(base.columns) == ORIGINAL_COLUMNS)
    # CSV round-trip turns empty failure_reason strings into NaN; normalise
    # before comparing, so the check tests values, not the file format.
    on_disk = df[ORIGINAL_COLUMNS].copy()
    on_disk["failure_reason"] = on_disk["failure_reason"].fillna("")
    check("regenerated base columns are identical to the CSV's",
          base[ORIGINAL_COLUMNS].reset_index(drop=True).equals(
              on_disk.reset_index(drop=True)))
    id_a = add_identifiers(base)
    id_b = add_identifiers(base)
    check("identifier generation is deterministic (seed 43)",
          id_a[IDENTIFIER_COLUMNS].equals(id_b[IDENTIFIER_COLUMNS]))
    check("identifiers present on all 10,000 rows",
          len(id_a) == 10_000 and id_a[IDENTIFIER_COLUMNS].notna().all().all())
    check("customer ids are unique", id_a["customer_id"].is_unique)

    # 6. Outcomes unchanged: metrics on the sanitised view == findings.json.
    with open("findings.json") as f:
        m = json.load(f)
    sm = compute_metrics(safe)
    check("overall SR unchanged after identifiers added", sm["overall_sr"] == m["overall_sr"])
    check("total transactions unchanged", sm["total_transactions"] == m["total_transactions"])
    check("successes unchanged", sm["successes"] == m["successes"])
    check("worst-bank SR unchanged", sm["sr_by_bank"][0]["success_rate"] == m["sr_by_bank"][0]["success_rate"])
    check("p95 latency unchanged", sm["p95_latency_ms"] == m["p95_latency_ms"])

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)


def _fails_closed():
    try:
        sanitize_frame(pd.DataFrame({"transaction_id": ["TXN000001"]}))
        return False
    except ValueError:
        return True


if __name__ == "__main__":
    main()
