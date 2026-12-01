"""Independent verification: recompute every headline number in findings.json
directly from data/transactions.csv with separate, straightforward code and
fail loudly on any mismatch. Run: python verify.py
"""
import json
import sys

import pandas as pd

TOL = 0.01  # percentage points


def check(name, got, want):
    ok = abs(got - want) <= TOL
    print(f"  {'OK ' if ok else 'FAIL'} {name}: recomputed={got}  reported={want}")
    return ok


def main():
    df = pd.read_csv("data/transactions.csv")
    with open("findings.json") as f:
        m = json.load(f)

    ok = True
    total = len(df)
    succ = int((df["status"] == "success").sum())
    ok &= check("total transactions", total, m["total_transactions"])
    ok &= check("successes", succ, m["successes"])
    ok &= check("overall SR %", round(succ / total * 100, 2), m["overall_sr"])

    # Worst bank, worst payment method, worst merchant — recomputed from scratch.
    for col, key in [("bank", "sr_by_bank"), ("payment_method", "sr_by_payment_method"),
                     ("merchant", "sr_by_merchant"), ("platform", "sr_by_platform"),
                     ("category", "sr_by_category")]:
        grp = df.groupby(col)["status"].apply(lambda s: (s == "success").mean() * 100)
        worst = grp.idxmin()
        worst_sr = round(grp.min(), 2)
        row = min(m[key], key=lambda r: r["success_rate"])
        ok &= check(f"worst {col} is {worst}", 1 if row[col] == worst else 0, 1)
        ok &= check(f"worst {col} SR %", worst_sr, row["success_rate"])

    # Worst bank x payment-method combo (min 100 txns).
    g = df.groupby(["bank", "payment_method"])["status"]
    combo = pd.DataFrame({
        "n": g.size(),
        "sr": g.apply(lambda s: (s == "success").mean() * 100),
    })
    combo = combo[combo["n"] >= 100]
    worst_combo = combo["sr"].idxmin()
    worst_combo_sr = round(combo["sr"].min(), 2)
    row = m["worst_combos"][0]
    ok &= check("worst combo is Coastal Bank + NetBanking",
                1 if (row["bank"], row["payment_method"]) == worst_combo else 0, 1)
    ok &= check("worst combo SR %", worst_combo_sr, row["success_rate"])

    # Top failure reason.
    failed = df[df["status"] == "failed"]
    top_reason = failed["failure_reason"].value_counts().idxmax()
    top_count = int(failed["failure_reason"].value_counts().iloc[0])
    ok &= check("top failure reason is Bank Decline", 1 if m["failure_reasons"][0]["failure_reason"] == top_reason else 0, 1)
    ok &= check("top failure reason count", top_count, m["failure_reasons"][0]["count"])

    # Latency percentiles.
    ok &= check("p95 latency ms", int(df["latency_ms"].quantile(0.95)), m["p95_latency_ms"])
    ok &= check("p50 latency ms", int(df["latency_ms"].median()), m["p50_latency_ms"])

    # Coastal Bank outage window, 18 Nov 14:00-18:00.
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    coastal = df[df["bank"] == "Coastal Bank"]
    window = coastal[(coastal["timestamp"] >= "2026-11-18 14:00") & (coastal["timestamp"] < "2026-11-18 18:00")]
    outage_sr = round((window["status"] == "success").mean() * 100, 2)
    ok &= check("Coastal outage-window SR %", outage_sr, m["coastal_outage_sr"])
    ok &= check("Coastal outage-window txns", len(window), m["coastal_outage_txns"])

    # Anomaly windows: 4-hour blocks with SR below threshold (min 30 txns).
    df["block"] = df["timestamp"].dt.floor("4h")
    blocks = df.groupby("block")["status"].apply(lambda s: (s == "success").mean() * 100)
    counts = df.groupby("block").size()
    blocks = blocks[counts >= 30]
    n_anom = int((blocks < m["anomaly_threshold"]).sum())
    ok &= check("anomaly windows count", n_anom, len(m["anomaly_windows"]))

    print("\nALL CHECKS PASSED" if ok else "\nVERIFICATION FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
