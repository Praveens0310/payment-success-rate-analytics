"""Generate a synthetic payment-transaction dataset for success-rate analysis.

Seeded for reproducibility (seed 42 for the analysis data). All merchants,
banks and platforms are fictional. No real payment data, credentials or APIs
are involved.

Synthetic identifier fields (customer id, phone, email, card last-4) are
added on a separate seed-43 stream by pii.add_identifiers() — see pii.py and
DATA-HANDLING.md. They exist so identifier handling is real work; they never
change the analysis columns.
"""
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from pii import add_identifiers

SEED = 42
N = 10_000
START = datetime(2026, 11, 1, 0, 0, 0)

rng = np.random.default_rng(SEED)
random.seed(SEED)

MERCHANTS = {
    # merchant: (category, base failure probability, amount range)
    "QuickKart": ("E-commerce", 0.06, (199, 4999)),
    "ShopNest": ("E-commerce", 0.07, (149, 3999)),
    "FlyAway Travels": ("Travel", 0.13, (1499, 24999)),
    "StayEase Hotels": ("Travel", 0.10, (999, 14999)),
    "StreamBox": ("Subscriptions", 0.05, (99, 999)),
    "FitLife Gym": ("Subscriptions", 0.06, (499, 2999)),
    "FoodDash": ("Food Delivery", 0.07, (99, 1499)),
    "MealKart": ("Food Delivery", 0.08, (79, 1299)),
    "PowerBill Pay": ("Utilities", 0.05, (199, 4999)),
    "CityWater Services": ("Utilities", 0.06, (99, 2999)),
}
MERCHANT_NAMES = list(MERCHANTS)
MERCHANT_W = np.array([0.16, 0.13, 0.09, 0.07, 0.11, 0.06, 0.13, 0.09, 0.09, 0.06])
MERCHANT_W = MERCHANT_W / MERCHANT_W.sum()

BANKS = [
    "National Trust Bank",
    "Meridian Bank",
    "Sunrise Bank",
    "Apex Bank",
    "Coastal Bank",          # problem bank: materially worse success rate
    "Union National Bank",
    "Horizon Bank",
]
BANK_W = np.array([0.20, 0.16, 0.15, 0.12, 0.13, 0.13, 0.11])
BANK_W = BANK_W / BANK_W.sum()

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "NetBanking", "Wallet"]
PM_W = np.array([0.42, 0.20, 0.16, 0.12, 0.10])

PLATFORMS = ["Mobile App", "Web", "Third-party Integration"]
PLATFORM_W = np.array([0.55, 0.32, 0.13])

# Extra failure probability added per segment (additive, on top of merchant base).
BANK_PENALTY = {
    "Coastal Bank": 0.14,   # chronic bank-side declines
    "Sunrise Bank": 0.02,
    "Horizon Bank": 0.01,
}
PM_PENALTY = {
    "NetBanking": 0.10,     # timeout-prone
    "Debit Card": 0.02,
    "Wallet": 0.01,
}
PLATFORM_PENALTY = {
    "Third-party Integration": 0.05,
    "Web": 0.01,
}

# Worst combination: Coastal Bank + NetBanking is far worse than either alone.
COMBO_PENALTY = {("Coastal Bank", "NetBanking"): 0.12}

# Failure-reason mix depends on the dominant cause for the segment.
REASON_PROFILES = {
    "default": [
        ("Insufficient Funds", 0.28),
        ("Bank Decline", 0.24),
        ("Timeout", 0.14),
        ("Authentication Failure", 0.12),
        ("Network Error", 0.10),
        ("Invalid Details", 0.07),
        ("Limit Exceeded", 0.05),
    ],
    "bank": [  # Coastal Bank failures are mostly bank declines
        ("Bank Decline", 0.52),
        ("Insufficient Funds", 0.16),
        ("Timeout", 0.10),
        ("Network Error", 0.09),
        ("Authentication Failure", 0.06),
        ("Invalid Details", 0.04),
        ("Limit Exceeded", 0.03),
    ],
    "netbanking": [  # NetBanking failures are mostly timeouts
        ("Timeout", 0.46),
        ("Bank Decline", 0.18),
        ("Insufficient Funds", 0.14),
        ("Network Error", 0.10),
        ("Authentication Failure", 0.06),
        ("Invalid Details", 0.04),
        ("Limit Exceeded", 0.02),
    ],
    "travel": [  # high-value travel: authentication + limits
        ("Authentication Failure", 0.30),
        ("Insufficient Funds", 0.24),
        ("Limit Exceeded", 0.16),
        ("Bank Decline", 0.14),
        ("Timeout", 0.08),
        ("Network Error", 0.05),
        ("Invalid Details", 0.03),
    ],
}

# Planned outage: Coastal Bank degraded 14:00-18:00 on 18 Nov 2026.
OUTAGE_START = datetime(2026, 11, 18, 14, 0, 0)
OUTAGE_END = datetime(2026, 11, 18, 18, 0, 0)
OUTAGE_PENALTY = 0.35


def pick_reason(rng, profile):
    reasons, weights = zip(*REASON_PROFILES[profile])
    return rng.choice(list(reasons), p=np.array(weights) / sum(weights))


def build_base_frame():
    """Build the 10,000-row analysis dataset (seed 42 only).

    The identifier columns are added separately by add_identifiers() on
    their own seed-43 stream, so this frame — and every metric computed
    from it — is identical with or without identifiers attached.
    """
    rows = []
    for i in range(N):
        ts = START + timedelta(minutes=int(rng.integers(0, 30 * 24 * 60)))
        merchant = str(rng.choice(MERCHANT_NAMES, p=MERCHANT_W))
        category, base_fail, (lo, hi) = MERCHANTS[merchant]
        bank = str(rng.choice(BANKS, p=BANK_W))
        pm = str(rng.choice(PAYMENT_METHODS, p=PM_W))
        platform = str(rng.choice(PLATFORMS, p=PLATFORM_W))
        amount = round(float(rng.uniform(lo, hi)), 2)

        p_fail = base_fail
        p_fail += BANK_PENALTY.get(bank, 0.0)
        p_fail += PM_PENALTY.get(pm, 0.0)
        p_fail += PLATFORM_PENALTY.get(platform, 0.0)
        p_fail += COMBO_PENALTY.get((bank, pm), 0.0)
        if bank == "Coastal Bank" and OUTAGE_START <= ts < OUTAGE_END:
            p_fail += OUTAGE_PENALTY
        p_fail = min(p_fail, 0.92)

        failed = rng.random() < p_fail
        if failed:
            if bank == "Coastal Bank":
                profile = "bank"
            elif pm == "NetBanking":
                profile = "netbanking"
            elif category == "Travel":
                profile = "travel"
            else:
                profile = "default"
            reason = pick_reason(rng, profile)
            # failures are slower; timeouts slowest
            latency = float(rng.normal(3200, 900)) if reason == "Timeout" else float(rng.normal(2100, 700))
        else:
            reason = ""
            latency = float(rng.normal(950, 350))

        latency = max(120, latency)
        rows.append({
            "transaction_id": f"TXN{i+1:06d}",
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "merchant": merchant,
            "category": category,
            "payment_method": pm,
            "bank": bank,
            "platform": platform,
            "amount_inr": amount,
            "status": "failed" if failed else "success",
            "failure_reason": reason,
            "latency_ms": round(latency),
        })

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def main():
    df = build_base_frame()
    # Synthetic identifiers on a separate seed-43 stream (see pii.py):
    # the 11 analysis columns below are untouched by this step.
    df = add_identifiers(df)
    df.to_csv("data/transactions.csv", index=False)
    print(f"wrote data/transactions.csv: {len(df)} rows")
    print(f"overall SR: {(df.status == 'success').mean() * 100:.2f}%")
    print(f"date range: {df.timestamp.min()} to {df.timestamp.max()}")


if __name__ == "__main__":
    main()
