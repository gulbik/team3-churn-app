import base64
import io
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from features import add_ratios

MODEL_DIR = Path(__file__).parent / "model"

NUMERIC_INPUTS = {
    "Call Failure": "Number of failed calls",
    "Subscription Length": "Subscription length (months)",
    "Seconds of Use": "Total seconds of calls",
    "Frequency of use": "Total number of calls",
    "Frequency of SMS": "Total number of SMS",
    "Distinct Called Numbers": "Number of distinct called numbers",
    "Customer Value": "Customer value",
}
AGE_GROUPS = [15, 25, 30, 45, 55]
COMPLAINS = {"No": 0, "Yes": 1}
STATUS = {"Active": 1, "Non-active": 2}
UNUSED_BY_MODEL = ["Tariff Plan", "Charge Amount"]
DEFAULT_CUSTOMER = {
    "Call Failure": 11,
    "Subscription Length": 36,
    "Seconds of Use": 2513,
    "Frequency of use": 47,
    "Frequency of SMS": 36,
    "Distinct Called Numbers": 31,
    "Customer Value": 246.4,
}

READABLE_NAMES = {
    "Seconds of Use": "Total seconds of calls",
    "Frequency of use": "Total number of calls",
    "Distinct Called Numbers": "Distinct called numbers",
    "sec_per_call": "Seconds per call",
    "sms_per_call": "SMS per call",
    "sec_per_month": "Seconds per subscription month",
    "numbers_per_call": "Distinct numbers per call",
    "Call Failure": "Failed calls",
    "Subscription Length": "Subscription length (months)",
    "Age": "Age group",
    "Customer Value": "Customer value",
    "Status_2": "Status",
    "Complains": "Complained",
}


@st.cache_resource
def load_model():
    pipe = joblib.load(MODEL_DIR / "churn_pipeline.joblib")
    return pipe, shap.TreeExplainer(pipe[-1])


def risk_decile(probability, edges):
    return int(np.searchsorted(edges, probability, side="right")) + 1


def display_value(name, raw):
    if name == "Status_2":
        return "Non-active" if raw["Status"] == 2 else "Active"
    if name == "Complains":
        return "Yes" if raw["Complains"] == 1 else "No"
    if name in ("sec_per_call", "sms_per_call", "sec_per_month", "numbers_per_call"):
        return f"{raw[name]:.1f}"
    if name == "Customer Value":
        return f"{raw[name]:.2f}"
    return f"{raw[name]:.0f}"


st.set_page_config(page_title="Churn risk", layout="centered")
pipe, explainer = load_model()
meta = json.loads((MODEL_DIR / "meta.json").read_text())

st.title("Customer churn risk")
st.caption("XGBoost model trained on the Iranian Churn dataset (Team 3).")

with st.form("customer"):
    col1, col2 = st.columns(2)
    values = {}
    for i, (column, label) in enumerate(NUMERIC_INPUTS.items()):
        high = meta["input_ranges"][column][1]
        default = DEFAULT_CUSTOMER[column]
        target = col1 if i % 2 == 0 else col2
        if column == "Customer Value":
            values[column] = target.number_input(label, min_value=0.0, max_value=float(high) * 2,
                                                 value=float(default), step=1.0, format="%.2f")
        else:
            values[column] = target.number_input(label, min_value=0, max_value=int(high) * 2,
                                                 value=int(default), step=1)
    values["Age"] = col2.selectbox("Age group (as recorded in the dataset)", AGE_GROUPS,
                                   index=AGE_GROUPS.index(30))
    values["Complains"] = COMPLAINS[col1.selectbox("Complained", list(COMPLAINS),
                                                   index=list(COMPLAINS).index("Yes"))]
    values["Status"] = STATUS[col2.selectbox("Status", list(STATUS),
                                             index=list(STATUS).index("Non-active"))]
    submitted = st.form_submit_button("Predict")

if submitted:
    for column in UNUSED_BY_MODEL:
        values[column] = meta["input_medians"][column]
    customer = pd.DataFrame([values])
    probability = float(pipe.predict_proba(customer)[0, 1])
    decile = risk_decile(probability, meta["decile_edges"])

    transformed = pipe[:-1].transform(customer)
    explanation = explainer(transformed)[0]
    raw = add_ratios(customer).iloc[0]
    names = [READABLE_NAMES[n] for n in transformed.columns]
    shown = [display_value(n, raw) for n in transformed.columns]
    explanation.feature_names = names
    explanation.display_data = np.array(shown, dtype=object)
    base_probability = 1 / (1 + np.exp(-float(explanation.base_values)))

    st.subheader("Result")
    c1, c2 = st.columns(2)
    c1.metric("Churn probability", f"{probability:.1%}")
    c2.metric("Risk group", f"{decile} of 10")
    group_rate = meta["decile_churn_rate"][decile - 1]
    st.write(f"The model estimates a **{probability:.1%}** chance that this customer leaves.")
    st.write(f"**Risk group {decile} of 10.** In the training data, **{group_rate:.1%}** of customers "
             f"in this group left.")
    st.caption("Training customers were ranked by predicted risk and split into 10 equal groups of about 250 "
               "customers: group 1 has the lowest risk, group 10 the highest. The share of customers who left "
               "in each group is computed from cross-validated predictions.")

    order = np.argsort(-np.abs(explanation.values))
    up = [f"{names[i]} = {shown[i]}" for i in order if explanation.values[i] > 0][:3]
    down = [f"{names[i]} = {shown[i]}" for i in order if explanation.values[i] < 0][:3]
    st.subheader("Why this prediction")
    if up:
        st.write("**Raise the risk:** " + "; ".join(up))
    if down:
        st.write("**Lower the risk:** " + "; ".join(down))
    st.caption(f"**How to read the chart.** The bottom value, E[f(X)], is the score of an average customer "
               f"(about {base_probability:.0%} chance of leaving). Each bar is one factor of this customer: red bars "
               "push the risk up, blue bars push it down. The top value, f(x), is this customer's final score. "
               "The numbers on the left are this customer's values. Scores are on the log-odds scale, so bar "
               "lengths are not percentage points.")
    plt.figure()
    shap.plots.waterfall(explanation, max_display=10, show=False)
    buffer = io.BytesIO()
    plt.gcf().savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close("all")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    st.markdown(f'<img src="data:image/png;base64,{encoded}" style="width:100%">', unsafe_allow_html=True)
