"""
U.S. Corporate Bankruptcy Prediction - Streamlit app
BDAA project: William Daniel, Aahan Kar, Saujas Patil, Kaushik Nallaigari

Needs these files in the same folder (made by the save code in TestRun.py):
  rf_model.joblib, log_model.joblib, meta.json, test_data.csv

Run locally:  streamlit run app.py
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

st.set_page_config(page_title="Bankruptcy Risk Predictor", layout="wide")

# Names from the Kaggle data card - double-check them there before presenting.
FEATURE_NAMES = {
    "X1": "Current assets",
    "X2": "Cost of goods sold",
    "X3": "Depreciation & amortization",
    "X4": "EBITDA",
    "X5": "Inventory",
    "X6": "Net income",
    "X7": "Total receivables",
    "X8": "Market value",
    "X9": "Net sales",
    "X10": "Total assets",
    "X11": "Total long-term debt",
    "X12": "EBIT",
    "X13": "Gross profit",
    "X14": "Total current liabilities",
    "X15": "Retained earnings",
    "X17": "Total liabilities",
    "X18": "Total operating expenses",
    "year": "Year",
}


def nice(col):
    """'X6' -> 'Net income (X6)'; engineered features get their readable label."""
    name = FEATURE_NAMES.get(col, col)
    return f"{name} ({col})" if col.startswith("X") else name


# ------------------------------------------------------------------
# Load models and data (cached so they load once)
# ------------------------------------------------------------------
@st.cache_resource
def load_models():
    rf = joblib.load("rf_model.joblib")
    lr = joblib.load("log_model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    return rf, lr, meta


@st.cache_data
def load_test_data():
    df = pd.read_csv("test_data.csv")
    df["risk_rf"] = rf.predict_proba(df[FEATURES])[:, 1]
    df["risk_lr"] = lr.predict_proba(df[LR_FEATURES])[:, 1]
    return df


try:
    rf, lr, meta = load_models()
except FileNotFoundError as e:
    st.error(
        f"Missing file: {e.filename}. Run the save code at the end of TestRun.py "
        "and put rf_model.joblib, log_model.joblib, meta.json and test_data.csv "
        "in the same folder as app.py."
    )
    st.stop()

FEATURES = meta["features"]                       # best model's features
LR_FEATURES = meta.get("lr_features", FEATURES)   # logistic regression's features
FEATURE_NAMES.update(meta.get("labels", {}))      # readable names for engineered features
BEST_NAME = meta.get("best_name", "Random forest (tuned)")
LR_NAME = meta.get("lr_name", "Logistic regression")

if "importances" in meta:
    IMPORTANCES = pd.Series(meta["importances"]).reindex(FEATURES).fillna(0)
else:
    IMPORTANCES = pd.Series(rf.feature_importances_, index=FEATURES)
IMPORTANCES = IMPORTANCES.sort_values(ascending=False)

df = load_test_data()
y_test = df["status_label"]

MODELS = {
    BEST_NAME: ("risk_rf", rf, FEATURES),
    LR_NAME: ("risk_lr", lr, LR_FEATURES),
}

# ------------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------------
st.sidebar.title("Settings")
model_name = st.sidebar.radio("Model", list(MODELS.keys()))
risk_col, model, model_feats = MODELS[model_name]

default_t = float(round(meta.get("threshold", 0.5) / 0.05) * 0.05)
threshold = st.sidebar.slider(
    "Decision threshold",
    min_value=0.05, max_value=0.95, value=default_t, step=0.05,
    help="Companies with a predicted risk at or above this are flagged as 'will fail'.",
)
st.sidebar.caption(
    f"Tuned threshold from training: {meta.get('threshold', 0.5):.2f}. "
    "Lower it to catch more failures (more false alarms); raise it for fewer false alarms."
)

st.title("U.S. Corporate Bankruptcy Predictor")
st.caption("Predicts whether a U.S. company will go bankrupt, using one year of its financial data.")

tab_predict, tab_perf, tab_explore, tab_about = st.tabs(
    ["Predict", "Model performance", "Explore", "About"]
)

# ------------------------------------------------------------------
# Tab 1: Predict
# ------------------------------------------------------------------
with tab_predict:
    st.subheader("Pick a company the model has never seen")

    only_failed = st.checkbox("Show only companies that actually failed", value=False)
    pool = df[df["status_label"] == 1] if only_failed else df
    companies = sorted(pool["company_name"].unique(), key=lambda s: int(s.split("_")[1]))

    c1, c2 = st.columns(2)
    company = c1.selectbox("Company", companies)
    rows = df[df["company_name"] == company].sort_values("year")
    year = c2.selectbox("Year", rows["year"].tolist(), index=len(rows) - 1)
    row = rows[rows["year"] == year].iloc[0]

    risk = float(row[risk_col])
    predicted_fail = risk >= threshold
    actual_fail = row["status_label"] == 1

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted risk of failure", f"{risk:.1%}")
    m2.metric("Prediction", "Will fail" if predicted_fail else "Will stay alive")
    m3.metric("What actually happened", "Failed that year" if actual_fail else "Not failed that year")

    if predicted_fail == actual_fail:
        st.success("The model got this one right.")
    elif predicted_fail:
        st.warning("False alarm: the model flagged this year, but the company didn't fail that year.")
    else:
        st.error("Missed failure: the model didn't flag the company's final year before it failed.")

    st.markdown(f"**{company}: predicted risk by year**")
    trend = pd.DataFrame(
        {"Predicted risk": rows[risk_col].values, "Threshold": threshold},
        index=rows["year"].values,
    )
    st.line_chart(trend)

    with st.expander("What if? Change this company's top financial numbers"):
        top = []
        for f in IMPORTANCES.index:
            if f == "year" or f not in model_feats:
                continue
            lo_f, hi_f = np.percentile(df[f], [1, 99])
            if hi_f > lo_f:
                top.append(f)
            if len(top) == 4:
                break
        st.caption(f"These are 4 of the features the {BEST_NAME.lower()} relies on most. "
                   "Changing one doesn't update features calculated from it.")

        edited = row[model_feats].astype(float).copy()
        cols = st.columns(2)
        for i, feat in enumerate(top):
            lo, hi = np.percentile(df[feat], [1, 99])
            current = float(np.clip(row[feat], lo, hi))
            edited[feat] = cols[i % 2].slider(
                nice(feat), float(lo), float(hi), current, key=f"whatif_{feat}"
            )

        new_risk = float(model.predict_proba(edited.to_frame().T[model_feats])[:, 1][0])
        st.metric(
            "Predicted risk with your changes",
            f"{new_risk:.1%}",
            delta=f"{(new_risk - risk) * 100:+.1f} points",
            delta_color="inverse",
        )

# ------------------------------------------------------------------
# Tab 2: Model performance
# ------------------------------------------------------------------
with tab_perf:
    st.subheader(f"{model_name} on the test set (threshold {threshold:.2f})")
    preds = (df[risk_col] >= threshold).astype(int)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Recall", f"{recall_score(y_test, preds, zero_division=0):.1%}",
              help="Share of companies that actually failed which the model caught.")
    p2.metric("Precision", f"{precision_score(y_test, preds, zero_division=0):.1%}",
              help="When the model said 'will fail', how often it was right.")
    p3.metric("F1 score", f"{f1_score(y_test, preds, zero_division=0):.3f}")
    p4.metric("Companies flagged", f"{int(preds.sum()):,}")

    st.markdown("**Confusion matrix**")
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    st.table(pd.DataFrame(
        cm,
        index=["Actually alive", "Actually failed"],
        columns=["Predicted alive", "Predicted fail"],
    ))

    st.markdown("**All models at this threshold**")
    rows_out = []
    for name, (col, _, _) in MODELS.items():
        p = (df[col] >= threshold).astype(int)
        rows_out.append({
            "Model": name,
            "Recall": recall_score(y_test, p, zero_division=0),
            "Precision": precision_score(y_test, p, zero_division=0),
            "F1": f1_score(y_test, p, zero_division=0),
            "Accuracy": (p == y_test).mean(),
        })
    rows_out.append({
        "Model": "Baseline (always 'alive')",
        "Recall": 0.0, "Precision": 0.0, "F1": 0.0,
        "Accuracy": (y_test == 0).mean(),
    })
    st.dataframe(
        pd.DataFrame(rows_out).set_index("Model").style.format("{:.3f}")
    )
    st.caption(
        "The baseline scores high accuracy while catching zero failures, which is "
        "why we judge models on recall and F1 instead."
    )

# ------------------------------------------------------------------
# Tab 3: Explore
# ------------------------------------------------------------------
with tab_explore:
    st.subheader("How rare is bankruptcy in the data?")
    counts = y_test.map({0: "Alive", 1: "Failed"}).value_counts()
    c1, c2 = st.columns([1, 2])
    c1.metric("Failed rows in test set", f"{(y_test == 1).mean():.1%}")
    c2.bar_chart(counts)

    st.subheader("Which features matter most?")
    c1, c2 = st.columns(2)

    best_imp = IMPORTANCES.head(10)
    best_imp.index = [nice(f) for f in best_imp.index]
    c1.markdown(f"**{BEST_NAME}: feature importance** (higher = more useful)")
    c1.bar_chart(best_imp, horizontal=True)

    coefs = lr.named_steps["logisticregression"].coef_[0]
    lr_coef = pd.Series(coefs, index=[nice(f) for f in LR_FEATURES])
    lr_top = lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).index).head(10)
    c2.markdown("**Logistic regression weights** (+ raises risk, − lowers risk)")
    c2.bar_chart(lr_top, horizontal=True)

# ------------------------------------------------------------------
# Tab 4: About
# ------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
**Team:** William Daniel, Aahan Kar, Saujas Patil, Kaushik Nallaigari (BDAA)

**Goal:** use yearly financial data to predict whether a U.S. company will go bankrupt.

**Data:** [American Companies Bankruptcy Prediction](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset)
on Kaggle: yearly financials for U.S. public companies, 1999–2018. 609 of 8,971 companies (6.8%) eventually failed.

**Method**
1. Checked the data: no missing values or duplicate rows.
2. Dropped X16 (identical to X9) and relabeled the target so only a failed company's final year counts as failed (0.77% of rows).
3. Split by company (80% train / 20% test) so no company appears in both sets.
4. Built financial ratios (the Altman Z-score ingredients, margins, leverage) and year-over-year trends (growth, changes, loss streaks).
5. Compared logistic regression, random forest and gradient boosting, with and without the new features, using 5-fold grouped cross-validation.
6. Compared the best model against the Altman Z-score (1968), the classic bankruptcy formula.
7. Chose a decision threshold, then tested once on the held-out companies shown in this app.
8. Ran a time-based test: trained on 1999–2014 and predicted 2015–2018.

**Limitations**
- Uses only financial data: no industry, management, economy or news.
- Failures are rare, so some false alarms are expected.
- Company IDs are anonymized.
- "Final year in the data" stands in for the bankruptcy year, since exact dates aren't given.
- Many features overlap (EBIT, EBITDA, gross profit), so individual weights should be read with care.

*Student project, not financial advice.*
"""
    )

    tt = meta.get("time_test")
    if tt:
        st.subheader("Can it predict the future?")
        st.markdown(
            f"Trained only on {tt['train_years']} and tested on {tt['test_years']} "
            f"({tt['test_failures']} failures): average precision **{tt['avg_precision']:.3f}** "
            f"vs. {tt['altman_avg_precision']:.3f} for the Altman Z-score and "
            f"{tt['random_guess']:.3f} for random guessing. ROC AUC **{tt['roc_auc']:.3f}**."
        )