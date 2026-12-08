"""Success-rate analysis for the synthetic payment-transaction dataset.

All headline numbers are computed from data/transactions.csv. Run as a script
to regenerate findings.json, or import compute_metrics() (the Streamlit
dashboard does this so the app always shows the same numbers as the report).

Privacy boundary: analysis only ever reads the SANITISED view
(pii.sanitize_frame) — raw identifier columns are dropped and replaced by
masked display values plus a hashed join key before any metric is computed.
See DATA-HANDLING.md.
"""
import json

import pandas as pd

from pii import sanitize_frame

SR_ALERT_THRESHOLD = 80.0  # 4-hour-block SR below this is flagged as an anomaly


def _sr_table(df, col):
    g = df.groupby(col)["status"].agg(
        transactions="count",
        successes=lambda s: (s == "success").sum(),
    )
    g["success_rate"] = (g["successes"] / g["transactions"] * 100).round(2)
    return g.sort_values("success_rate").reset_index()


def compute_metrics(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["is_success"] = df["status"] == "success"
    total = len(df)
    successes = int(df["is_success"].sum())
    overall_sr = round(successes / total * 100, 2)

    failed = df[~df["is_success"]]
    reason = (
        failed.groupby("failure_reason")
        .size()
        .sort_values(ascending=False)
        .rename("count")
        .reset_index()
    )
    reason["share_of_failures"] = (reason["count"] / len(failed) * 100).round(2)
    reason["share_of_all_txns"] = (reason["count"] / total * 100).round(2)

    # Worst bank x payment-method combinations (min 100 txns).
    combo = df.groupby(["bank", "payment_method"])["is_success"].agg(
        ["count", "mean"]
    ).reset_index()
    combo = combo[combo["count"] >= 100].copy()
    combo["success_rate"] = (combo["mean"] * 100).round(2)
    combo = combo.sort_values("success_rate").reset_index(drop=True)

    # Anomaly flagging on 4-hour blocks (hourly SR is too noisy at ~14 txns/hour
    # to alert on; a 4h block holds ~55 txns). Flag blocks below the threshold.
    df["block"] = df["timestamp"].dt.floor("4h")
    blocks = df.groupby("block")["is_success"].agg(["count", "mean"]).reset_index()
    blocks["success_rate"] = (blocks["mean"] * 100).round(2)
    blocks = blocks[blocks["count"] >= 30]
    anomalies = blocks[blocks["success_rate"] < SR_ALERT_THRESHOLD].copy()
    anomalies = anomalies.sort_values("success_rate")

    # Coastal Bank during the 18 Nov outage window vs its own baseline.
    coastal = df[df["bank"] == "Coastal Bank"]
    in_window = (coastal["timestamp"] >= "2026-11-18 14:00") & (coastal["timestamp"] < "2026-11-18 18:00")
    outage_sr = round(coastal[in_window]["is_success"].mean() * 100, 2) if in_window.any() else None
    coastal_baseline_sr = round(coastal[~in_window]["is_success"].mean() * 100, 2)

    return {
        "total_transactions": total,
        "successes": successes,
        "failures": total - successes,
        "overall_sr": overall_sr,
        "sr_by_merchant": _sr_table(df, "merchant").to_dict("records"),
        "sr_by_category": _sr_table(df, "category").to_dict("records"),
        "sr_by_bank": _sr_table(df, "bank").to_dict("records"),
        "sr_by_payment_method": _sr_table(df, "payment_method").to_dict("records"),
        "sr_by_platform": _sr_table(df, "platform").to_dict("records"),
        "failure_reasons": reason.to_dict("records"),
        "worst_combos": combo.head(5).to_dict("records"),
        "best_combo_sr": round(float(combo["success_rate"].max()), 2),
        "worst_combo_sr": round(float(combo["success_rate"].min()), 2),
        "p50_latency_ms": int(df["latency_ms"].median()),
        "p95_latency_ms": int(df["latency_ms"].quantile(0.95)),
        "p95_latency_success_ms": int(df[df["is_success"]]["latency_ms"].quantile(0.95)),
        "p95_latency_failed_ms": int(df[~df["is_success"]]["latency_ms"].quantile(0.95)),
        "anomaly_windows": anomalies[["block", "count", "success_rate"]].rename(
            columns={"block": "window_start"}
        ).to_dict("records"),
        "anomaly_threshold": SR_ALERT_THRESHOLD,
        "coastal_outage_sr": outage_sr,
        "coastal_baseline_sr": coastal_baseline_sr,
        "coastal_outage_txns": int(in_window.sum()),
    }


def main():
    df = sanitize_frame(pd.read_csv("data/transactions.csv"))
    m = compute_metrics(df)
    with open("findings.json", "w") as f:
        json.dump(m, f, indent=2, default=str)
    print(f"overall SR: {m['overall_sr']}%  ({m['successes']}/{m['total_transactions']})")
    print(f"failures: {m['failures']} ({100 - m['overall_sr']:.2f}%)")
    print(f"p50 latency: {m['p50_latency_ms']} ms | p95: {m['p95_latency_ms']} ms")
    print(f"p95 latency success: {m['p95_latency_success_ms']} ms | failed: {m['p95_latency_failed_ms']} ms")
    print("\nWorst banks:")
    for r in m["sr_by_bank"][:3]:
        print(f"  {r['bank']}: {r['success_rate']}% ({r['transactions']} txns)")
    print("\nWorst payment methods:")
    for r in m["sr_by_payment_method"][:3]:
        print(f"  {r['payment_method']}: {r['success_rate']}% ({r['transactions']} txns)")
    print("\nWorst bank x payment-method combos:")
    for r in m["worst_combos"]:
        print(f"  {r['bank']} + {r['payment_method']}: {r['success_rate']}% ({r['count']} txns)")
    print("\nTop failure reasons:")
    for r in m["failure_reasons"][:4]:
        print(f"  {r['failure_reason']}: {r['count']} ({r['share_of_failures']}% of failures)")
    print(f"\nAnomaly windows (4h-block SR < {m['anomaly_threshold']}%): {len(m['anomaly_windows'])}")
    for a in m["anomaly_windows"][:8]:
        print(f"  {a['window_start']}: {a['success_rate']}% ({a['count']} txns)")
    print(f"\nCoastal Bank 18 Nov 14:00-18:00 outage window SR: {m['coastal_outage_sr']}% "
          f"vs its baseline {m['coastal_baseline_sr']}% ({m['coastal_outage_txns']} txns)")
    print("\nwrote findings.json")


if __name__ == "__main__":
    main()
