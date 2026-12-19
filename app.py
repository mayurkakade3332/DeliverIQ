"""Local interactive checkout simulator."""

from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="DeliverIQ • Dispatch", layout="wide")
st.markdown(
    """<style>.stApp {background:#f4f7f5;color:#163831}
[data-testid=stMetric]{background:#103d35;color:white;padding:20px;border-radius:16px}
[data-testid=stMetric] *{color:white}
h1,h2,h3 {letter-spacing:-.035em}
</style>""",
    unsafe_allow_html=True,
)
st.caption("DELIVERIQ    /    PS3     •     DISPATCH LAB")
st.title("What should we tell the customer?")
if not all(Path(f).exists() for f in ["models.joblib", "promise.joblib"]):
    st.info("Run python train.py first, then refresh the page.")
    st.stop()


@st.cache_resource
def load_models(stamp):
    return joblib.load("models.joblib")


(rname, reg), (cname, clf) = load_models(Path("models.joblib").stat().st_mtime)
with st.sidebar:
    st.header("Order details")
    city = st.selectbox("City", ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"])
    dist = st.slider("Distance (km)", 0.1, 22.4, 6.0, 0.1)
    prep = st.slider("Estimated prep (min)", 3, 37, 15)
    vehicle = st.selectbox(
        "Assigned vehicle", ["bicycle", "motorbike", "scooter", "e-bike"]
    )
    weather = st.selectbox("Weather", ["Rain", "Clear", "Cloudy", "Fog", "Storm"])
    traffic = st.selectbox("Traffic", ["Jam", "High", "Medium", "Low"])
    day = st.selectbox("Day", ["Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu"])
    hour = st.slider("Order hour", 8, 23, 21)
    with st.expander("Rider and restaurant"):
        items = st.slider("Items", 1, 10, 3)
        rr = st.slider("Rider rating", 3.15, 5.0, 4.5, 0.05)
        xp = st.slider("Experience (months)", 0, 59, 18)
        rest = st.slider("Restaurant rating", 2.6, 5.0, 4.2, 0.1)
        multi = st.slider("Other deliveries", 0, 2, 1)
        festival = st.checkbox("Festival day")
cols = pd.read_csv("data/deliveriq_test.csv", nrows=0).columns[1:]
other = "motorbike" if vehicle != "motorbike" else "bicycle"
X = pd.DataFrame(
    [
        [
            city,
            dist,
            prep,
            items,
            hour,
            day,
            weather,
            traffic,
            rr,
            xp,
            v,
            int(festival),
            multi,
            rest,
        ]
        for v in [vehicle, other]
    ],
    columns=cols,
)
minutes = reg.predict(X)
risk = clf.predict_proba(X)[:, 1]


@st.cache_resource
def load_promise(stamp):
    return joblib.load("promise.joblib")


promise, margin = load_promise(Path("promise.joblib").stat().st_mtime)
import numpy as np

deadlines = np.ceil(promise.predict(X) + margin).astype(int)
audit = pd.read_csv("reports/audit.csv")
live, results = st.tabs(["Order forecast", "Model evaluation"])
with live:
    st.subheader(f"{city} · {day} {hour}:00 · {vehicle.title()}")
    a, b, c = st.columns(3)
    a.metric("Delivery estimate", f"{minutes[0]:.1f} min")
    b.metric("Two stars or fewer", f"{risk[0]:.1%}")
    c.metric("Coupon review at 50%", "Review" if risk[0] >= 0.5 else "No flag")
    st.info(
        f"Suggested promise • {deadlines[0]} minutes. The target is 90% on-time delivery across orders. Audit coverage was {audit.coverage.iloc[0]:.1%} on 800 orders."
    )
    st.subheader(f"What if we switch to a {other}?")
    st.write(
        f"Estimated change of {minutes[1]-minutes[0]:+.1f} minutes and {100*(risk[1]-risk[0]):+.1f} percentage points in low-rating risk."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Vehicle": [vehicle, other],
                "Minutes": minutes.round(1),
                "Promise (min)": deadlines,
                "Risk (%)": (risk * 100).round(1),
            }
        ),
        hide_index=True,
    )
    st.caption(
        "Only the vehicle changes. This is a model comparison. It cannot establish a causal effect. The review threshold is illustrative."
    )
with results:
    st.write(f"Delivery time • {rname}   /   Rating risk • {cname}")
    st.caption(
        "Five validation folds. Higher R² and AUC are better. Lower MAE is better."
    )
    table = pd.read_csv("reports/comparison.csv")
    task = st.radio("Outcome", ["delivery_min", "low_rating"], horizontal=True)
    metric = "R2" if task == "delivery_min" else "AUC"
    st.dataframe(
        table[table.target == task]
        .dropna(axis=1, how="all")
        .sort_values(metric, ascending=False)
        .round(4),
        hide_index=True,
    )
    st.image(
        "reports/" + ("residual" if task == "delivery_min" else "roc") + ".png",
        width=550,
    )
