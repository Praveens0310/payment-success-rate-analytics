"""Streamlit dashboard: Payment Transaction Success-Rate Analytics.

Run locally:  streamlit run app.py
All numbers come from analysis.compute_metrics() over data/transactions.csv,
so the dashboard always agrees with findings.json and the README.
"""
import pandas as pd
import streamlit as st

from analysis import compute_metrics
from pii import sanitize_frame

st.set_page_config(page_title="Payment Success-Rate Analytics", layout="wide")
st.title("Payment Transaction Success-Rate Analytics")
st.caption(
    "Synthetic dataset of 10,000 transactions (1-30 Nov 2026). "
    "All merchants, banks and platforms are fictional."
)
st.caption(
    "Customer identifiers are masked (phone/email/card) and join keys are "
    "SHA-256 hashed — the dashboard never sees raw personal data. "
    "See DATA-HANDLING.md."
)

df = sanitize_frame(pd.read_csv("data/transactions.csv"))
m = compute_metrics(df)

# KPI cards
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Overall success rate", f"{m['overall_sr']}%")
c2.metric("Transactions", f"{m['total_transactions']:,}")
c3.metric("Failed", f"{m['failures']:,} ({100 - m['overall_sr']:.2f}%)")
c4.metric("p95 latency", f"{m['p95_latency_ms']} ms")
c5.metric("Anomaly windows (4h SR < 80%)", len(m["anomaly_windows"]))

st.divider()

# Segment breakdowns
st.subheader("Success rate by segment")
t1, t2 = st.tabs(["Bank / Payment method", "Merchant / Category / Platform"])
with t1:
    a, b = st.columns(2)
    a.write("By bank / issuer")
    a.bar_chart(pd.DataFrame(m["sr_by_bank"]).set_index("bank")["success_rate"])
    a.dataframe(pd.DataFrame(m["sr_by_bank"]), hide_index=True)
    b.write("By payment method")
    b.bar_chart(pd.DataFrame(m["sr_by_payment_method"]).set_index("payment_method")["success_rate"])
    b.dataframe(pd.DataFrame(m["sr_by_payment_method"]), hide_index=True)
with t2:
    a, b, c = st.columns(3)
    a.write("By merchant")
    a.bar_chart(pd.DataFrame(m["sr_by_merchant"]).set_index("merchant")["success_rate"])
    b.write("By category")
    b.bar_chart(pd.DataFrame(m["sr_by_category"]).set_index("category")["success_rate"])
    c.write("By platform")
    c.bar_chart(pd.DataFrame(m["sr_by_platform"]).set_index("platform")["success_rate"])

st.divider()

# Failure analysis
st.subheader("Failure analysis")
a, b = st.columns(2)
a.write("Failure reasons (share of all failures)")
a.bar_chart(pd.DataFrame(m["failure_reasons"]).set_index("failure_reason")["share_of_failures"])
a.dataframe(pd.DataFrame(m["failure_reasons"]), hide_index=True)
b.write("Worst bank x payment-method combinations")
b.dataframe(pd.DataFrame(m["worst_combos"]), hide_index=True)
b.metric("Best combo SR", f"{m['best_combo_sr']}%")
b.metric("Worst combo SR", f"{m['worst_combo_sr']}%")
b.metric("p95 latency — success", f"{m['p95_latency_success_ms']} ms")
b.metric("p95 latency — failed", f"{m['p95_latency_failed_ms']} ms")

st.divider()

# Root-cause findings
st.subheader("Root-cause findings")
worst_bank = m["sr_by_bank"][0]
worst_pm = m["sr_by_payment_method"][0]
worst_merchant = m["sr_by_merchant"][0]
st.markdown(
    f"""
- **{worst_bank['bank']} is the weakest issuer** at {worst_bank['success_rate']}% SR
  ({worst_bank['transactions']} txns) — driven by bank declines, which are
  {m['failure_reasons'][0]['share_of_failures']}% of all failures.
- **{worst_pm['payment_method']} is the weakest payment method** at
  {worst_pm['success_rate']}% SR, driven by timeouts.
- **Worst combination: {m['worst_combos'][0]['bank']} + {m['worst_combos'][0]['payment_method']}**
  at {m['worst_combos'][0]['success_rate']}% SR
  ({m['worst_combos'][0]['count']} txns) — the two weak segments compound.
- **{worst_merchant['merchant']} is the weakest merchant** at
  {worst_merchant['success_rate']}% SR ({worst_merchant['transactions']} txns).
- **Outage window:** Coastal Bank SR fell to {m['coastal_outage_sr']}% during
  18 Nov 14:00-18:00 vs its {m['coastal_baseline_sr']}% baseline
  ({m['coastal_outage_txns']} txns in the window).
- **Latency signal:** failed transactions are far slower (p95
  {m['p95_latency_failed_ms']} ms) than successful ones (p95
  {m['p95_latency_success_ms']} ms) — latency is a leading indicator of failure.
"""
)

st.divider()

# Anomalies
st.subheader(f"Anomaly flagging — 4-hour-block SR below {m['anomaly_threshold']}%")
if m["anomaly_windows"]:
    st.dataframe(pd.DataFrame(m["anomaly_windows"]), hide_index=True)
else:
    st.write("No 4-hour blocks below the threshold.")

st.divider()
st.caption(
    "Data is synthetic and generated with a fixed seed (see generate_data.py). "
    "KPI definitions: SR = successful / total transactions; failure rate by reason = "
    "failures with that reason / total failures; p95 latency = 95th percentile of "
    "latency_ms. Alerts fire when a 4-hour block's SR drops below 80%."
)
