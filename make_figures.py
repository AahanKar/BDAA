"""
make_figures.py - presentation / poster figures for the
U.S. Corporate Bankruptcy Prediction project (BDAA)

Run AFTER TestRun.py (it uses the saved models and meta.json).
Saves every figure as a 300-dpi PNG in a "figures" folder next to this file.

Install once:
  /usr/local/bin/python3 -m pip install seaborn matplotlib
Run:
  /usr/local/bin/python3 make_figures.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
CSV_PATH = "american_bankruptcy.csv"  # <-- use the SAME path as pd.read_csv(...) in TestRun.py
HORIZON = 1                           # must match TestRun.py

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

FEATURE_NAMES = {
    "X1": "Current assets", "X2": "Cost of goods sold", "X3": "Depreciation & amort.",
    "X4": "EBITDA", "X5": "Inventory", "X6": "Net income", "X7": "Total receivables",
    "X8": "Market value", "X9": "Net sales", "X10": "Total assets",
    "X11": "Long-term debt", "X12": "EBIT", "X13": "Gross profit",
    "X14": "Current liabilities", "X15": "Retained earnings",
    "X17": "Total liabilities", "X18": "Operating expenses", "year": "Year",
}
nice = lambda c: FEATURE_NAMES.get(c, c)

# Color-blind-friendly pair (blue vs orange) + a neutral
C_ALIVE, C_FAIL, C_MID = "#3B6FB6", "#E07B39", "#9AA5B1"
GROUP_COLORS = {"Never failed": C_ALIVE,
                "Failed: earlier years": C_MID,
                "Failed: final year": C_FAIL}

sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titleweight": "bold"})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("  saved", name)


# ------------------------------------------------------------------
# Load data (same cleaning + labeling as TestRun.py)
# ------------------------------------------------------------------
csv = CSV_PATH if os.path.isabs(CSV_PATH) else os.path.join(HERE, CSV_PATH)
df = pd.read_csv(csv)
df = df.drop(columns=["X16"])
df["status_label"] = df["status_label"].map({"alive": 0, "failed": 1})
df["failed_company"] = df["status_label"]
last_year = df.groupby("company_name")["year"].transform("max")
df["status_label"] = ((df["failed_company"] == 1) & (df["year"] > last_year - HORIZON)).astype(int)
df["years_to_end"] = last_year - df["year"]
df["group"] = np.select(
    [df["failed_company"] == 0, df["status_label"] == 1],
    ["Never failed", "Failed: final year"],
    default="Failed: earlier years",
)

with open(os.path.join(HERE, "meta.json")) as f:
    meta = json.load(f)
FEATURES = meta["features"]
THRESH = float(meta.get("threshold", 0.5))
LR_FEATURES = meta.get("lr_features", FEATURES)
FEATURE_NAMES.update(meta.get("labels", {}))
BEST = meta.get("best_name", "Random forest")
LRN = meta.get("lr_name", "Logistic regression")
FIN = [c for c in df.columns if c.startswith("X")]   # raw financial columns

rf = joblib.load(os.path.join(HERE, "rf_model.joblib"))
lr = joblib.load(os.path.join(HERE, "log_model.joblib"))
test = pd.read_csv(os.path.join(HERE, "test_data.csv"))
y_test = test["status_label"].values
p_rf = rf.predict_proba(test[FEATURES])[:, 1]
p_lr = lr.predict_proba(test[LR_FEATURES])[:, 1]

if "importances" in meta:
    rf_imp = pd.Series(meta["importances"]).reindex(FEATURES).fillna(0)
else:
    rf_imp = pd.Series(rf.feature_importances_, index=FEATURES)
rf_imp = rf_imp.drop("year", errors="ignore")
# Figures 4-5 plot raw dollar columns, so use the most important RAW columns there
TOP4 = [c for c in rf_imp.sort_values(ascending=False).index if c in FIN][:4]

print(f"Making figures in {OUT}")

# ------------------------------------------------------------------
# Fig 1: How rare is bankruptcy?
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
comp = df.groupby("company_name")["failed_company"].max().map({0: "Never failed", 1: "Failed"})
comp_counts = comp.value_counts().reindex(["Never failed", "Failed"])
axes[0].bar(comp_counts.index, comp_counts.values, color=[C_ALIVE, C_FAIL])
axes[0].set_title("Companies")
for i, v in enumerate(comp_counts.values):
    axes[0].text(i, v, f"{v:,}\n({v / comp_counts.sum():.1%})", ha="center", va="bottom")
row_counts = df["status_label"].map({0: "Not failing that year", 1: "Failed that year"}).value_counts()
row_counts = row_counts.reindex(["Not failing that year", "Failed that year"])
axes[1].bar(row_counts.index, row_counts.values, color=[C_ALIVE, C_FAIL])
axes[1].set_title("Company-years (what the model predicts)")
for i, v in enumerate(row_counts.values):
    axes[1].text(i, v, f"{v:,}\n({v / row_counts.sum():.2%})", ha="center", va="bottom")
for ax in axes:
    ax.set_ylabel("Count")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
fig.suptitle("Figure 1. Bankruptcy is rare in the data", fontweight="bold")
fig.tight_layout()
save(fig, "fig1_class_balance.png")

# ------------------------------------------------------------------
# Fig 2: Bankruptcies by year
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 5))
by_year = df[df["status_label"] == 1].groupby("year").size()
ax.bar(by_year.index.astype(str), by_year.values, color=C_FAIL)
ax.set_xlabel("Year (last year of financial data)")
ax.set_ylabel("Companies that failed")
ax.set_title("Figure 2. Bankruptcies by year")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
save(fig, "fig2_failures_by_year.png")

# ------------------------------------------------------------------
# Fig 3: Correlation heatmap (lower triangle, like the BDAA poster)
# ------------------------------------------------------------------
corr = df[FIN].corr(method="spearman")
corr.index = corr.columns = [nice(c) for c in FIN]
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, center=0,
            annot=True, fmt=".2f", annot_kws={"size": 8}, linewidths=0.5,
            cbar_kws={"shrink": 0.7, "label": "Spearman correlation"}, ax=ax)
ax.grid(False)
ax.set_title("Figure 3. Correlation between financial features")
save(fig, "fig3_correlation_heatmap.png")

# ------------------------------------------------------------------
# Fig 4: Top features by group (box plots)
# ------------------------------------------------------------------
order = list(GROUP_COLORS.keys())
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
for ax, feat in zip(axes.flat, TOP4):
    sns.boxplot(data=df, x="group", y=feat, hue="group", order=order, hue_order=order,
                palette=GROUP_COLORS, showfliers=False, legend=False, ax=ax)
    ax.set_yscale("symlog", linthresh=1)
    lows, highs = [], []
    for _, g in df.groupby("group")[feat]:
        q1, q3 = g.quantile([0.25, 0.75])
        iqr = q3 - q1
        lows.append(max(g.min(), q1 - 1.5 * iqr))
        highs.append(min(g.max(), q3 + 1.5 * iqr))
    lo, hi = min(lows), max(highs)
    ax.set_ylim(lo * 2 if lo < 0 else 0, hi * 2)
    ax.set_title(nice(feat))
    ax.set_xlabel("")
    ax.set_ylabel("Value ($ millions, symlog scale)")
    plt.setp(ax.get_xticklabels(), rotation=12)
fig.suptitle("Figure 4. Most important features: failed vs. healthy companies\n"
             "(outliers hidden for readability)", fontweight="bold")
fig.tight_layout()
save(fig, "fig4_top_features_boxplots.png")

# ------------------------------------------------------------------
# Fig 5: Warning signs - how features change approaching the end
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
window = df[df["years_to_end"] <= 10].copy()
window["Company type"] = window["failed_company"].map({0: "Never failed", 1: "Eventually failed"})
for ax, feat in zip(axes.flat, TOP4):
    med = window.groupby(["Company type", "years_to_end"])[feat].median().reset_index()
    sns.lineplot(data=med, x="years_to_end", y=feat, hue="Company type", marker="o",
                 palette={"Never failed": C_ALIVE, "Eventually failed": C_FAIL}, ax=ax)
    ax.invert_xaxis()
    ax.set_title(nice(feat))
    ax.set_xlabel("Years before last report (0 = final year)")
    ax.set_ylabel("Median ($ millions)")
    ax.legend(title="", fontsize=10)
fig.suptitle("Figure 5. Warning signs: median values in the years before the last report",
             fontweight="bold")
fig.tight_layout()
save(fig, "fig5_warning_signs.png")

# ------------------------------------------------------------------
# Fig 6: Confusion matrices (both models, tuned threshold)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (name, p) in zip(axes, [(LRN, p_lr), (BEST, p_rf)]):
    pred = (p >= THRESH).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    labels = np.array([[f"{v:,}\n({v / cm[i].sum():.0%} of row)" for v in row]
                       for i, row in enumerate(cm)])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Predicted OK", "Predicted fail"],
                yticklabels=["Actually OK", "Actually failed"],
                annot_kws={"size": 12})
    ax.grid(False)
    ax.set_title(f"{name}\nrecall {recall_score(y_test, pred, zero_division=0):.2f} | "
                 f"precision {precision_score(y_test, pred, zero_division=0):.2f} | "
                 f"F1 {f1_score(y_test, pred, zero_division=0):.2f}")
fig.suptitle(f"Figure 6. Confusion matrices on test companies (threshold = {THRESH:.2f})",
             fontweight="bold")
fig.tight_layout()
save(fig, "fig6_confusion_matrices.png")

# ------------------------------------------------------------------
# Fig 7: Precision-recall and ROC curves
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
base_rate = y_test.mean()
for name, p, color in [(LRN, p_lr, C_ALIVE), (BEST, p_rf, C_FAIL)]:
    prec, rec, _ = precision_recall_curve(y_test, p)
    axes[0].plot(rec, prec, color=color, lw=2,
                 label=f"{name} (AP = {average_precision_score(y_test, p):.3f})")
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[1].plot(fpr, tpr, color=color, lw=2,
                 label=f"{name} (AUC = {roc_auc_score(y_test, p):.3f})")
axes[0].axhline(base_rate, ls="--", color="gray", label=f"Random guess ({base_rate:.3f})")
axes[0].set(xlabel="Recall (share of failures caught)", ylabel="Precision",
            title="Precision-recall curve", xlim=(0, 1), ylim=(0, 1.02))
axes[1].plot([0, 1], [0, 1], ls="--", color="gray", label="Random guess (0.500)")
axes[1].set(xlabel="False positive rate", ylabel="True positive rate (recall)",
            title="ROC curve", xlim=(0, 1), ylim=(0, 1.02))
for ax in axes:
    ax.legend(fontsize=10, loc="best")
fig.suptitle("Figure 7. How well each model separates failing companies", fontweight="bold")
fig.tight_layout()
save(fig, "fig7_pr_roc_curves.png")

# ------------------------------------------------------------------
# Fig 8: Choosing the threshold
# ------------------------------------------------------------------
ts = np.arange(0.05, 0.96, 0.01)
rows = []
for t in ts:
    pred = (p_rf >= t).astype(int)
    rows.append({"Threshold": t,
                 "Recall": recall_score(y_test, pred, zero_division=0),
                 "Precision": precision_score(y_test, pred, zero_division=0),
                 "F1": f1_score(y_test, pred, zero_division=0)})
tdf = pd.DataFrame(rows).melt("Threshold", var_name="Metric", value_name="Score")
fig, ax = plt.subplots(figsize=(12, 6))
sns.lineplot(data=tdf, x="Threshold", y="Score", hue="Metric", lw=2.5,
             palette={"Recall": C_FAIL, "Precision": C_ALIVE, "F1": "#2E2E2E"}, ax=ax)
ax.axvline(THRESH, ls="--", color="gray")
ax.text(THRESH + 0.01, 0.95, f"chosen = {THRESH:.2f}", color="gray")
ax.set(ylim=(0, 1), title=f"Figure 8. {BEST}: the recall vs. precision trade-off")
save(fig, "fig8_threshold_tradeoff.png")

# ------------------------------------------------------------------
# Fig 9: What drives the prediction?
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
top_rf = rf_imp.sort_values().tail(10)
axes[0].barh([nice(c) for c in top_rf.index], top_rf.values, color=C_FAIL)
axes[0].set(title=f"{BEST}:\nfeature importance", xlabel="Importance")
coefs = pd.Series(lr.named_steps["logisticregression"].coef_[0], index=LR_FEATURES)
top_lr = coefs.reindex(coefs.abs().sort_values().index).tail(10)
axes[1].barh([nice(c) for c in top_lr.index], top_lr.values,
             color=[C_FAIL if v > 0 else C_ALIVE for v in top_lr.values])
axes[1].axvline(0, color="black", lw=0.8)
axes[1].set(title="Logistic regression: weights\n(orange raises risk, blue lowers risk)",
            xlabel="Weight (scaled features)")
fig.suptitle("Figure 9. What drives the bankruptcy prediction?", fontweight="bold")
fig.tight_layout()
save(fig, "fig9_feature_importance.png")

# ------------------------------------------------------------------
# Fig 10: Predicted risk by actual outcome
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))
risk = pd.DataFrame({"Predicted risk": p_rf,
                     "Actual": np.where(y_test == 1, "Failed that year", "Not failing that year")})
sns.histplot(data=risk, x="Predicted risk", hue="Actual", stat="density", common_norm=False,
             bins=40, element="step", palette={"Failed that year": C_FAIL,
                                               "Not failing that year": C_ALIVE}, ax=ax)
ax.axvline(THRESH, ls="--", color="gray")
ax.set_title(f"Figure 10. {BEST}: predicted risk for failed vs. other company-years")
save(fig, "fig10_risk_distribution.png")

print("Done. Open the 'figures' folder to see the PNGs.")