"""Responsible handling of sensitive (identifier) fields in the payment
dataset.

The transaction dataset is synthetic, but it now carries the identifier
fields a real payments feed would have — customer id, phone, email and card
last-4 — so that handling them responsibly is real work, not a claim:

* identifiers are generated on a SEPARATE seeded stream (seed 43), so the
  seed-42 analysis data — and every published metric — is byte-for-byte
  unchanged;
* raw identifiers NEVER reach analysis, the dashboard, exports or logs:
  analysis.py and app.py only ever see the sanitised view produced by
  sanitize_frame();
* display uses masking, joins use a one-way hash — the raw value is stored
  nowhere outside data/transactions.csv itself.

See DATA-HANDLING.md for the full policy.
"""
import hashlib
import re

import numpy as np
import pandas as pd

PII_SEED = 43
IDENTIFIER_COLUMNS = ["customer_id", "customer_phone", "customer_email", "card_last4"]
HASH_SALT = "payment-sr-analytics-pii-v1"

# Masked values must never match a raw-identifier pattern.
PHONE_RE = re.compile(r"\b\d{10}\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def add_identifiers(df, seed=PII_SEED):
    """Attach synthetic identifier columns to a generated transaction frame.

    Uses its own RNG stream (default seed 43) so the seed-42 analysis
    columns are untouched: same rows, same order, same values. Every
    identifier is synthetic and fictional — no real personal data.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    cust_nums = rng.choice(np.arange(100000, 1000000), size=n, replace=False)
    phones = rng.integers(10000000, 100000000, size=n)  # 8 digits after "98"
    last4s = rng.integers(1000, 10000, size=n)

    out = df.copy()
    out["customer_id"] = [f"CUST-{num}" for num in cust_nums]
    out["customer_phone"] = [f"98{int(p):08d}" for p in phones]
    out["customer_email"] = [f"cust{int(num)}@synthpay.example" for num in cust_nums]
    out["card_last4"] = [f"{int(v):04d}" for v in last4s]
    return out


def mask_phone(phone):
    """Show first 2 and last 2 digits only: 9812345678 -> 98******78."""
    s = str(phone)
    return s[:2] + "******" + s[-2:] if len(s) == 10 else "**********"


def mask_email(email):
    """Show first character of the local part only: cust123@x.example -> c***@x.example."""
    local, _, domain = str(email).partition("@")
    return (local[:1] + "***@" + domain) if domain else "***"


def mask_card(last4):
    """Card shown as **** **** **** 1234 — full number is never stored."""
    return f"**** **** **** {str(last4)[-4:]}"


def hash_identifier(value, salt=HASH_SALT):
    """One-way SHA-256 join key. Deterministic (same input -> same key, so
    joins and dedup still work) and irreversible: the raw value cannot be
    recovered from the hash."""
    return hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()


def sanitize_frame(df):
    """Return the analysis-safe view: raw identifiers removed, masked
    display columns and a hashed join key kept instead.

    This is the ONLY view analysis.py and app.py are allowed to read.
    Raises if a raw identifier column is missing (fail closed: never let
    an unmasked frame slip through as "sanitised").
    """
    missing = [c for c in IDENTIFIER_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"sanitize_frame: identifier columns missing: {missing}")
    out = df.copy()
    out["customer_key"] = out["customer_id"].map(hash_identifier)
    out["customer_phone_masked"] = out["customer_phone"].map(mask_phone)
    out["customer_email_masked"] = out["customer_email"].map(mask_email)
    out["card_masked"] = out["card_last4"].map(mask_card)
    out = out.drop(columns=IDENTIFIER_COLUMNS)
    return out


def audit_no_raw_pii(df):
    """Scan every column for unmasked phone numbers or email addresses.

    Returns a list of violations like "column 'x': 12 raw phone numbers".
    An empty list means the frame is safe to display, export or log.

    Every column is scanned as text (phones read back from CSV as integers
    must not evade the scan). The \\b anchors keep one-way hashes safe: a
    run of digits inside a longer hex hash has no word boundary, so only
    standalone 10-digit values match.
    """
    violations = []
    for col in df.columns:
        text = df[col].dropna().astype(str)
        n_phones = sum(bool(PHONE_RE.search(v)) for v in text)
        n_emails = sum(bool(EMAIL_RE.search(v)) for v in text)
        if n_phones:
            violations.append(f"column '{col}': {n_phones} raw phone number(s)")
        if n_emails:
            violations.append(f"column '{col}': {n_emails} raw email address(es)")
    return violations


def main():
    df = pd.read_csv("data/transactions.csv")
    print(f"raw rows: {len(df)}  columns: {list(df.columns)}")
    raw_violations = audit_no_raw_pii(df)
    print(f"raw frame audit: {len(raw_violations)} violation type(s) (expected: identifiers present)")
    for v in raw_violations:
        print(f"  - {v}")
    safe = sanitize_frame(df)
    safe_violations = audit_no_raw_pii(safe)
    print(f"sanitised frame audit: {safe_violations or 'clean — no raw identifiers'}")
    print("\nsample sanitised row:")
    print(safe.iloc[0][["transaction_id", "customer_key", "customer_phone_masked",
                        "customer_email_masked", "card_masked"]].to_string())


if __name__ == "__main__":
    main()
