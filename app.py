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
UNKNOWN = "Not specified"
COMPLAINS = {UNKNOWN: np.nan, "No": 0, "Yes": 1}
STATUS = {UNKNOWN: np.nan, "Active": 1, "Non-active": 2}
UNUSED_BY_MODEL = ["Tariff Plan", "Charge Amount"]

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
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    return pipe, meta, shap.TreeExplainer(pipe[-1])


def risk_decile(probability, edges):
    return int(np.searchsorted(edges, probability, side="right")) + 1


def decile_text(decile):
    if decile == 1:
        return "Among the 10% of customers with the lowest predicted risk."
    if decile == 10:
        return "Among the 10% of customers with the highest predicted risk."
    return f"Higher predicted risk than about {(decile - 1) * 10}% of customers."


def display_value(name, raw, entered):
    if name == "Status_2":
        text = "Non-active" if raw["Status"] == 2 else "Active"
        return text if not pd.isna(entered["Status"]) else f"{text} (not specified)"
    if name == "Complains":
        text = "Yes" if raw["Complains"] == 1 else "No"
        return text if not pd.isna(entered["Complains"]) else f"{text} (not specified)"
    if name in ("sec_per_call", "sms_per_call", "sec_per_month", "numbers_per_call"):
        return f"{raw[name]:.1f}"
    if name == "Customer Value":
        return f"{raw[name]:.2f}"
    return f"{raw[name]:.0f}"


st.set_page_config(page_title="Churn risk", layout="centered")
pipe, meta, explainer = load_model()

st.title("Customer churn risk")
st.caption("XGBoost model trained on the Iranian Churn dataset (Team 3).")

with st.form("customer"):
    col1, col2 = st.columns(2)
    values = {}
    for i, (column, label) in enumerate(NUMERIC_INPUTS.items()):
        high = meta["input_ranges"][column][1]
        median = meta["input_medians"][column]
        target = col1 if i % 2 == 0 else col2
        if column == "Customer Value":
            values[column] = target.number_input(label, min_value=0.0, max_value=float(high) * 2,
                                                 value=float(median), step=1.0, format="%.2f")
        else:
            values[column] = target.number_input(label, min_value=0, max_value=int(high) * 2,
                                                 value=int(round(median)), step=1)
    values["Age"] = col2.selectbox("Age group (as recorded in the dataset)", AGE_GROUPS,
                                   index=AGE_GROUPS.index(30))
    values["Complains"] = COMPLAINS[col1.selectbox("Complained (optional)", list(COMPLAINS))]
    values["Status"] = STATUS[col2.selectbox("Status (optional)", list(STATUS))]
    submitted = st.form_submit_button("Predict")

if submitted:
    for column in UNUSED_BY_MODEL:
        values[column] = meta["input_medians"][column]
    customer = pd.DataFrame([values])
    probability = float(pipe.predict_proba(customer)[0, 1])
    decile = risk_decile(probability, meta["decile_edges"])

    transformed = pipe[:-1].transform(customer)
    explanation = explainer(transformed)[0]
    imputers = pipe[1].named_transformers_
    filled = customer.fillna({"Complains": imputers["flag"].statistics_[0],
                              "Status": imputers["binary"][0].statistics_[1]})
    raw = add_ratios(filled).iloc[0]
    names = [READABLE_NAMES[n] for n in transformed.columns]
    shown = [display_value(n, raw, values) for n in transformed.columns]
    explanation.feature_names = names
    explanation.display_data = np.array(shown, dtype=object)
    base_probability = 1 / (1 + np.exp(-float(explanation.base_values)))

    st.subheader("Result")
    c1, c2 = st.columns(2)
    c1.metric("Churn probability", f"{probability:.1%}")
    c2.metric("Risk group", f"{decile} of 10")
    st.write(f"The model estimates a **{probability:.1%}** chance that this customer leaves. "
             f"Risk group {decile} of 10: {decile_text(decile)}")
    st.caption("For comparison, 15.7% of customers in the data left. Most customers who stay receive very low "
               "predictions, so a probability of a few percent can still fall into a middle risk group.")

    order = np.argsort(-np.abs(explanation.values))
    up = [f"{names[i]} = {shown[i]}" for i in order if explanation.values[i] > 0][:3]
    down = [f"{names[i]} = {shown[i]}" for i in order if explanation.values[i] < 0][:3]
    st.subheader("Why this prediction")
    if up:
        st.write("**Raise the risk:** " + "; ".join(up))
    if down:
        st.write("**Lower the risk:** " + "; ".join(down))
    st.caption(f"Read the chart from the bottom up. It starts from the model's baseline E[f(X)] "
               f"(about {base_probability:.0%} churn risk); each bar adds "
               "(red) or subtracts (blue) the effect of one factor, and the top value f(x) is this customer's score. "
               "Bar lengths are on the log-odds scale, not in percentage points. "
               "Fields marked \"not specified\" were filled with the most common value in the training data.")
    plt.figure()
    shap.plots.waterfall(explanation, max_display=10, show=False)
    buffer = io.BytesIO()
    plt.gcf().savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close("all")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    st.markdown(f'<img src="data:image/png;base64,{encoded}" style="width:100%">', unsafe_allow_html=True)
