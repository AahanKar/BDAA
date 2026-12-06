"""
upgrade.py - Version 2 of the U.S. Corporate Bankruptcy Prediction model (BDAA)

What this adds on top of TestRun.py:
  1. Financial ratios (the Altman Z-score ingredients and more)
  2. Year-over-year trend features (growth, changes, loss streaks)
  3. The Altman Z-score (1968) as a classic finance baseline to beat
  4. A gradient boosting model (HistGradientBoostingClassifier)
  5. A time-based test: train on 1999-2014, test on 2015-2018
  6. (switches below) tuned gradient boosting, an RF + GB ensemble, and two
     robustness checks: without the 'year' feature, and with HORIZON = 2

It also saves the best model for app.py and make_figures.py, and writes
3 new figures (fig11-fig13) plus model_comparison.csv.

Run (takes ~15-30 minutes with all switches on; set them to False to go faster):
  /usr/local/bin/python3 upgrade.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_val_predict, cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "american_bankruptcy.csv")
HORIZON = 1            # only a failed company's final year counts as failed
SEED = 42

# Switches: set to False to skip a step and save time
RUN_TUNING = True      # random search for better gradient boosting settings (~5-10 min)
RUN_ENSEMBLE = True    # add an ensemble that averages random forest + gradient boosting
RUN_CHECKS = True      # robustness checks: without 'year', and HORIZON = 2 (~5-10 min)
TUNING_ITER = 12       # how many setting combinations the tuning tries
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

LABELS = {
    "working_capital_to_assets": "Working capital / assets",
    "retained_earnings_to_assets": "Retained earnings / assets",
    "ebit_to_assets": "EBIT / assets",
    "market_value_to_liabilities": "Market value / liabilities",
    "sales_to_assets": "Sales / assets",
    "net_income_to_assets": "Return on assets",
    "liabilities_to_assets": "Liabilities / assets",
    "current_ratio": "Current ratio",
    "long_term_debt_to_assets": "Long-term debt / assets",
    "gross_margin": "Gross margin",
    "ebitda_margin": "EBITDA margin",
    "net_margin": "Net margin",
    "log_total_assets": "Company size (log assets)",
    "log_market_value": "Log market value",
    "negative_net_income": "Net loss (1 = yes)",
    "negative_equity": "Negative equity (1 = yes)",
    "altman_z": "Altman Z-score",
    "has_prev_year": "Has prior year (1 = yes)",
    "sales_growth": "Sales growth",
    "assets_growth": "Asset growth",
    "market_value_growth": "Market value growth",
    "change_roa": "Change in return on assets",
    "change_liabilities_to_assets": "Change in liabilities / assets",
    "change_retained_earnings_to_assets": "Change in retained earnings / assets",
    "change_altman_z": "Change in Altman Z-score",
    "years_in_data": "Years in data so far",
    "loss_streak": "Years of losses in a row",
}

RAW_NAMES = {
    "X1": "Current assets", "X2": "Cost of goods sold", "X3": "Depreciation & amort.",
    "X4": "EBITDA", "X5": "Inventory", "X6": "Net income", "X7": "Total receivables",
    "X8": "Market value", "X9": "Net sales", "X10": "Total assets", "X11": "Long-term debt",
    "X12": "EBIT", "X13": "Gross profit", "X14": "Current liabilities",
    "X15": "Retained earnings", "X17": "Total liabilities", "X18": "Operating expenses",
    "year": "Year",
}
NAMES = {**RAW_NAMES, **LABELS}

print("=" * 60 + "\nUPGRADE: ratios, trends, Altman Z, gradient boosting\n" + "=" * 60)

# ------------------------------------------------------------------
# 1. Load, clean, relabel (same as TestRun.py)
# ------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df = df.drop(columns=["X16"])
df["status_label"] = df["status_label"].map({"alive": 0, "failed": 1})
df["failed_company"] = df["status_label"]
last_year = df.groupby("company_name")["year"].transform("max")
df["status_label"] = ((df["failed_company"] == 1) & (df["year"] > last_year - HORIZON)).astype(int)
df = df.sort_values(["company_name", "year"]).reset_index(drop=True)
print(f"Rows: {len(df):,} | failed rows: {df['status_label'].sum():,}")

# ------------------------------------------------------------------
# 2. Feature engineering
# ------------------------------------------------------------------
def safe_div(a, b):
    """a / b, but NaN when b is (almost) zero instead of infinity."""
    return a / b.where(b.abs() > 1e-6)

TA, TL = df["X10"], df["X17"]
eng = pd.DataFrame(index=df.index)

# --- ratios ---
eng["working_capital_to_assets"] = safe_div(df["X1"] - df["X14"], TA)
eng["retained_earnings_to_assets"] = safe_div(df["X15"], TA)
eng["ebit_to_assets"] = safe_div(df["X12"], TA)
eng["market_value_to_liabilities"] = safe_div(df["X8"], TL)
eng["sales_to_assets"] = safe_div(df["X9"], TA)
eng["net_income_to_assets"] = safe_div(df["X6"], TA)
eng["liabilities_to_assets"] = safe_div(TL, TA)
eng["current_ratio"] = safe_div(df["X1"], df["X14"])
eng["long_term_debt_to_assets"] = safe_div(df["X11"], TA)
eng["gross_margin"] = safe_div(df["X13"], df["X9"])
eng["ebitda_margin"] = safe_div(df["X4"], df["X9"])
eng["net_margin"] = safe_div(df["X6"], df["X9"])
eng["log_total_assets"] = np.log1p(TA.clip(lower=0))
eng["log_market_value"] = np.log1p(df["X8"].clip(lower=0))
eng["negative_net_income"] = (df["X6"] < 0).astype(int)
eng["negative_equity"] = (TL > TA).astype(int)

# Cap extreme ratios so a few tiny companies don't dominate (fixed bounds, no data leakage)
ratio_cols = [c for c in eng.columns if c not in
              ("log_total_assets", "log_market_value", "negative_net_income", "negative_equity")]
eng = eng.replace([np.inf, -np.inf], np.nan)
eng[ratio_cols] = eng[ratio_cols].clip(-10, 10)
eng["market_value_to_liabilities"] = safe_div(df["X8"], TL).clip(0, 50)

# --- Altman Z-score (1968): 1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MV/TL + 1.0 Sales/TA ---
eng["altman_z"] = (1.2 * eng["working_capital_to_assets"] + 1.4 * eng["retained_earnings_to_assets"]
                   + 3.3 * eng["ebit_to_assets"] + 0.6 * eng["market_value_to_liabilities"]
                   + 1.0 * eng["sales_to_assets"])

# --- year-over-year trends (only use the PAST, never the future) ---
company = df["company_name"]
prev_raw = df.groupby("company_name")[["X9", "X10", "X8"]].shift(1)
prev_eng = eng.groupby(company)[["net_income_to_assets", "liabilities_to_assets",
                                 "retained_earnings_to_assets", "altman_z"]].shift(1)

eng["has_prev_year"] = prev_raw["X10"].notna().astype(int)
eng["sales_growth"] = safe_div(df["X9"] - prev_raw["X9"], prev_raw["X9"].abs()).clip(-5, 5)
eng["assets_growth"] = safe_div(df["X10"] - prev_raw["X10"], prev_raw["X10"].abs()).clip(-5, 5)
eng["market_value_growth"] = safe_div(df["X8"] - prev_raw["X8"], prev_raw["X8"].abs()).clip(-5, 5)
eng["change_roa"] = (eng["net_income_to_assets"] - prev_eng["net_income_to_assets"]).clip(-10, 10)
eng["change_liabilities_to_assets"] = (eng["liabilities_to_assets"] - prev_eng["liabilities_to_assets"]).clip(-10, 10)
eng["change_retained_earnings_to_assets"] = (eng["retained_earnings_to_assets"]
                                             - prev_eng["retained_earnings_to_assets"]).clip(-10, 10)
eng["change_altman_z"] = (eng["altman_z"] - prev_eng["altman_z"]).clip(-50, 50)
eng["years_in_data"] = df.groupby("company_name").cumcount()


def streak(s):
    out, run = [], 0
    for v in s:
        run = run + 1 if v else 0
        out.append(run)
    return pd.Series(out, index=s.index)

eng["loss_streak"] = eng["negative_net_income"].groupby(company).transform(streak)

eng = eng.replace([np.inf, -np.inf], np.nan).fillna(0)
df = pd.concat([df, eng], axis=1)

RAW = ["year"] + [c for c in df.columns if c.startswith("X")]
ENG = list(eng.columns)
ALL = RAW + ENG
print(f"Features: {len(RAW)} raw + {len(ENG)} engineered = {len(ALL)}")

# ------------------------------------------------------------------
# 3. Same company split as TestRun.py (same test companies)
# ------------------------------------------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, test_idx = next(gss.split(df, groups=df["company_name"]))
train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
y_train, y_test = train_df["status_label"], test_df["status_label"]
groups = train_df["company_name"]
cv = GroupKFold(n_splits=5)
print(f"Train rows: {len(train_df):,} | Test rows: {len(test_df):,} ({y_test.sum()} failures)")

# ------------------------------------------------------------------
# 4. Models
# ------------------------------------------------------------------
def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))

def make_rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=1)

def make_gb():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          class_weight="balanced", early_stopping=False,
                                          random_state=SEED)

def fit_full(model, X, y):
    """Fit on all the given rows, using every CPU core for random forests."""
    if isinstance(model, RandomForestClassifier):
        model.set_params(n_jobs=-1)
    elif isinstance(model, VotingClassifier):
        model.set_params(rf__n_jobs=-1)
    return model.fit(X, y)

# --- Tuning: try random combinations of gradient boosting settings ---
GB_TUNED = {}
if RUN_TUNING:
    print(f"\nTuning gradient boosting: {TUNING_ITER} setting combinations x 5 folds...")
    search = RandomizedSearchCV(
        make_gb(),
        {"learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
         "max_iter": [200, 300, 400, 600],
         "max_leaf_nodes": [15, 31, 63],
         "min_samples_leaf": [20, 40, 80, 150],
         "l2_regularization": [0.0, 0.5, 1.0, 3.0],
         "max_features": [0.5, 0.8, 1.0]},
        n_iter=TUNING_ITER, scoring="average_precision", cv=cv,
        random_state=SEED, n_jobs=-1,
    )
    search.fit(train_df[ALL], y_train, groups=groups)
    GB_TUNED = search.best_params_
    print(f"  Best settings: {GB_TUNED}")
    print(f"  Their CV avg precision: {search.best_score_:.3f} "
          "(a little optimistic: chosen on these same folds)")

def make_gb_tuned():
    return make_gb().set_params(**GB_TUNED)

# --- Ensemble: average the random forest's and gradient boosting's probabilities ---
def make_ens():
    gb = make_gb_tuned() if RUN_TUNING else make_gb()
    return VotingClassifier([("rf", make_rf()), ("gb", gb)], voting="soft")

CANDIDATES = {
    "Logistic regression (raw)": (make_lr, RAW),
    "Random forest (raw)": (make_rf, RAW),
    "Logistic regression (ratios + trends)": (make_lr, ALL),
    "Random forest (ratios + trends)": (make_rf, ALL),
    "Gradient boosting (ratios + trends)": (make_gb, ALL),
}
if RUN_TUNING:
    CANDIDATES["Gradient boosting, tuned (ratios + trends)"] = (make_gb_tuned, ALL)
if RUN_ENSEMBLE:
    CANDIDATES["Ensemble, RF + GB (ratios + trends)"] = (make_ens, ALL)

# ------------------------------------------------------------------
# 5. Cross-validation on training data (fair comparison)
# ------------------------------------------------------------------
print("\n5-fold grouped cross-validation (average precision = area under PR curve)")
rows = []
for name, (make, feats) in CANDIDATES.items():
    s = cross_validate(make(), train_df[feats], y_train, groups=groups, cv=cv,
                       scoring=["average_precision", "roc_auc"], n_jobs=-1)
    rows.append({"Model": name,
                 "CV avg precision": s["test_average_precision"].mean(),
                 "CV avg precision std": s["test_average_precision"].std(),
                 "CV ROC AUC": s["test_roc_auc"].mean()})
    print(f"  {name:44s} AP {rows[-1]['CV avg precision']:.3f} "
          f"(± {rows[-1]['CV avg precision std']:.3f}) | AUC {rows[-1]['CV ROC AUC']:.3f}")
results = pd.DataFrame(rows).set_index("Model")

overall_best = results["CV avg precision"].idxmax()
tree_names = [n for n in CANDIDATES if not n.startswith("Logistic")]
best_name = results.loc[tree_names, "CV avg precision"].idxmax()   # main model for the app
best_make, best_feats = CANDIDATES[best_name]
print(f"\nBest model overall by CV: {overall_best}")
print(f"Best tree model (used as the main model in the app): {best_name}")

# ------------------------------------------------------------------
# 6. Threshold for the best model (out-of-fold, training data only)
# ------------------------------------------------------------------
oof = cross_val_predict(best_make(), train_df[best_feats], y_train, groups=groups, cv=cv,
                        method="predict_proba", n_jobs=-1)[:, 1]
ts = np.arange(0.05, 0.95, 0.01)
f1s = [f1_score(y_train, (oof >= t).astype(int), zero_division=0) for t in ts]
best_t = float(ts[int(np.argmax(f1s))])
print(f"Chosen threshold: {best_t:.2f}")

# ------------------------------------------------------------------
# 7. Final test on held-out companies (all models + Altman baseline)
# ------------------------------------------------------------------
fitted, test_probs = {}, {}
for name, (make, feats) in CANDIDATES.items():
    m = fit_full(make(), train_df[feats], y_train)
    fitted[name] = m
    test_probs[name] = m.predict_proba(test_df[feats])[:, 1]
    results.loc[name, "Test avg precision"] = average_precision_score(y_test, test_probs[name])
    results.loc[name, "Test ROC AUC"] = roc_auc_score(y_test, test_probs[name])

# Altman Z: lower Z = more risk, so use -Z as the risk score
z_test = test_df["altman_z"]
test_probs["Altman Z-score (1968 formula)"] = -z_test.values
results.loc["Altman Z-score (1968 formula)", "Test avg precision"] = average_precision_score(y_test, -z_test)
results.loc["Altman Z-score (1968 formula)", "Test ROC AUC"] = roc_auc_score(y_test, -z_test)
results.loc["Random guess", "Test avg precision"] = y_test.mean()
results.loc["Random guess", "Test ROC AUC"] = 0.5

best_pred = (test_probs[best_name] >= best_t).astype(int)
altman_pred = (z_test < 1.81).astype(int)  # Altman's classic "distress zone"
for label, pred in [(best_name, best_pred), ("Altman Z-score (1968 formula)", altman_pred)]:
    results.loc[label, "Test recall"] = recall_score(y_test, pred, zero_division=0)
    results.loc[label, "Test precision"] = precision_score(y_test, pred, zero_division=0)
    results.loc[label, "Test F1"] = f1_score(y_test, pred, zero_division=0)

pd.set_option("display.width", 200)
print("\nFINAL RESULTS (test companies the models never saw)")
print(results.round(3).to_string())
print(f"\nRecall/precision/F1 for the best model use threshold {best_t:.2f};"
      " for Altman they use its classic cutoff Z < 1.81.")
results.round(4).to_csv(os.path.join(HERE, "model_comparison.csv"))

# ------------------------------------------------------------------
# 8. Time-based test: train 1999-2014, test 2015-2018
# ------------------------------------------------------------------
past, future = df[df["year"] <= 2014], df[df["year"] >= 2015]
tm = fit_full(best_make(), past[best_feats], past["status_label"])
p_future = tm.predict_proba(future[best_feats])[:, 1]
pred_future = (p_future >= best_t).astype(int)
yf = future["status_label"]
time_result = {
    "train_years": "1999-2014", "test_years": "2015-2018",
    "test_failures": int(yf.sum()),
    "avg_precision": float(average_precision_score(yf, p_future)),
    "roc_auc": float(roc_auc_score(yf, p_future)),
    "recall": float(recall_score(yf, pred_future, zero_division=0)),
    "precision": float(precision_score(yf, pred_future, zero_division=0)),
    "f1": float(f1_score(yf, pred_future, zero_division=0)),
    "altman_avg_precision": float(average_precision_score(yf, -future["altman_z"])),
    "random_guess": float(yf.mean()),
}
print("\nTIME-BASED TEST: train 1999-2014 -> predict 2015-2018")
print(f"  {best_name}: AP {time_result['avg_precision']:.3f} | AUC {time_result['roc_auc']:.3f} | "
      f"recall {time_result['recall']:.2f} | precision {time_result['precision']:.2f} | "
      f"F1 {time_result['f1']:.2f}")
print(f"  Altman Z AP {time_result['altman_avg_precision']:.3f} | random guess AP {time_result['random_guess']:.3f}")

# ------------------------------------------------------------------
# 8b. Robustness checks
# ------------------------------------------------------------------
checks = {}
if RUN_CHECKS:
    # (a) Does the model need 'year'? Same model, same split, without that one column.
    no_year = [f for f in best_feats if f != "year"]
    s = cross_validate(best_make(), train_df[no_year], y_train, groups=groups, cv=cv,
                       scoring="average_precision", n_jobs=-1)
    m = fit_full(best_make(), train_df[no_year], y_train)
    checks["without_year"] = {
        "cv_avg_precision": float(s["test_score"].mean()),
        "test_avg_precision": float(average_precision_score(y_test, m.predict_proba(test_df[no_year])[:, 1])),
        "with_year_cv_avg_precision": float(results.loc[best_name, "CV avg precision"]),
        "with_year_test_avg_precision": float(results.loc[best_name, "Test avg precision"]),
    }
    c = checks["without_year"]
    print("\nCHECK 1: without the 'year' feature")
    print(f"  CV AP   {c['with_year_cv_avg_precision']:.3f} with year -> {c['cv_avg_precision']:.3f} without")
    print(f"  Test AP {c['with_year_test_avg_precision']:.3f} with year -> {c['test_avg_precision']:.3f} without")

    # (b) HORIZON = 2: label a failed company's last TWO years as failures
    ly = df.groupby("company_name")["year"].transform("max")
    y2 = ((df["failed_company"] == 1) & (df["year"] > ly - 2)).astype(int)
    y2_train, y2_test = y2.loc[train_df.index], y2.loc[test_df.index]
    s = cross_validate(best_make(), train_df[best_feats], y2_train, groups=groups, cv=cv,
                       scoring=["average_precision", "roc_auc"], n_jobs=-1)
    m = fit_full(best_make(), train_df[best_feats], y2_train)
    p2 = m.predict_proba(test_df[best_feats])[:, 1]
    h1_ap = float(results.loc[best_name, "Test avg precision"])
    h2_ap = float(average_precision_score(y2_test, p2))
    checks["horizon_2"] = {
        "failure_rows": int(y2.sum()),
        "cv_avg_precision": float(s["test_average_precision"].mean()),
        "test_avg_precision": h2_ap,
        "test_roc_auc": float(roc_auc_score(y2_test, p2)),
        "base_rate": float(y2_test.mean()),
        "lift": h2_ap / float(y2_test.mean()),
        "horizon_1_test_avg_precision": h1_ap,
        "horizon_1_base_rate": float(y_test.mean()),
        "horizon_1_lift": h1_ap / float(y_test.mean()),
        "horizon_1_test_roc_auc": float(results.loc[best_name, "Test ROC AUC"]),
    }
    c = checks["horizon_2"]
    print("\nCHECK 2: HORIZON = 2 (predict failure within 2 years)")
    print(f"  Failure rows: {c['failure_rows']:,} (vs. {int(df['status_label'].sum()):,} with HORIZON = 1)")
    print(f"  Test AP {c['test_avg_precision']:.3f} (random {c['base_rate']:.3f}, {c['lift']:.0f}x random) | "
          f"AUC {c['test_roc_auc']:.3f}")
    print(f"  HORIZON = 1 for comparison: AP {h1_ap:.3f} (random {c['horizon_1_base_rate']:.3f}, "
          f"{c['horizon_1_lift']:.0f}x random) | AUC {c['horizon_1_test_roc_auc']:.3f}")
    print("  Compare the AUCs: AP and 'x random' both depend on how common failures are,")
    print("  and HORIZON = 2 doubles that, so those two numbers aren't comparable across horizons.")

# ------------------------------------------------------------------
# 9. Which features matter? (permutation importance on the test set)
# ------------------------------------------------------------------
best_model = fitted[best_name]
print("\nComputing feature importance (a minute or two)...")
perm = permutation_importance(best_model, test_df[best_feats], y_test,
                              scoring="average_precision", n_repeats=5,
                              random_state=SEED, n_jobs=-1)
importances = pd.Series(perm.importances_mean, index=best_feats).sort_values(ascending=False)
print("Top 10 features:")
for f, v in importances.head(10).items():
    print(f"  {NAMES.get(f, f):40s} {v:.4f}")

# ------------------------------------------------------------------
# 10. Figures
# ------------------------------------------------------------------
plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 12,
                     "axes.titleweight": "bold"})
C_RAW, C_ENG, C_ALT, C_GRAY = "#9AA5B1", "#E07B39", "#3B6FB6", "#6B7280"

# Fig 11: model comparison
order = list(CANDIDATES) + ["Altman Z-score (1968 formula)", "Random guess"]
vals = results.loc[order, "Test avg precision"]
colors = [C_ENG if "ratios" in n else C_ALT if "Altman" in n else C_GRAY if n == "Random guess" else C_RAW
          for n in order]
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(order[::-1], vals.values[::-1], color=colors[::-1])
for b, v in zip(bars, vals.values[::-1]):
    ax.text(v + 0.003, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center")
ax.set_xlabel("Average precision on test companies (higher is better)")
ax.set_title("Figure 11. Ratios and trends vs. raw data vs. the Altman Z-score")
ax.grid(axis="x", alpha=0.3)
fig.savefig(os.path.join(FIG_DIR, "fig11_model_comparison.png"))
plt.close(fig)

# Fig 12: precision-recall curves
fig, ax = plt.subplots(figsize=(10, 7))
for name, color, ls in [(best_name, C_ENG, "-"),
                        ("Random forest (raw)", C_RAW, "-"),
                        ("Altman Z-score (1968 formula)", C_ALT, "--")]:
    prec, rec, _ = precision_recall_curve(y_test, test_probs[name])
    ax.plot(rec, prec, color=color, ls=ls, lw=2.2,
            label=f"{name} (AP = {results.loc[name, 'Test avg precision']:.3f})")
ax.axhline(y_test.mean(), color=C_GRAY, ls=":", label=f"Random guess ({y_test.mean():.3f})")
ax.set(xlabel="Recall (share of failures caught)", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
       title="Figure 12. Precision-recall: our best model vs. raw data vs. Altman Z")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)
fig.savefig(os.path.join(FIG_DIR, "fig12_pr_vs_altman.png"))
plt.close(fig)

# Fig 13: top features
top = importances.head(15)[::-1]
fig, ax = plt.subplots(figsize=(11, 7))
ax.barh([NAMES.get(f, f) for f in top.index], top.values,
        color=[C_ENG if f in ENG else C_RAW for f in top.index])
ax.set_xlabel("Drop in average precision when the feature is shuffled")
ax.set_title(f"Figure 13. Most important features ({best_name})\n"
             "orange = engineered ratio/trend, gray = raw column")
ax.grid(axis="x", alpha=0.3)
fig.savefig(os.path.join(FIG_DIR, "fig13_engineered_importance.png"))
plt.close(fig)
print("\nSaved figures fig11-fig13 and model_comparison.csv")

# ------------------------------------------------------------------
# 11. Save for app.py and make_figures.py
# ------------------------------------------------------------------
lr_name = "Logistic regression (ratios + trends)"
joblib.dump(best_model, os.path.join(HERE, "rf_model.joblib"), compress=3)
joblib.dump(fitted[lr_name], os.path.join(HERE, "log_model.joblib"), compress=3)
keep = ["company_name", "year", "status_label", "failed_company"] + [c for c in ALL if c != "year"]
test_df[keep].to_csv(os.path.join(HERE, "test_data.csv"), index=False)
meta = {
    "threshold": best_t,
    "features": best_feats,
    "best_name": best_name,
    "overall_best_cv": overall_best,
    "lr_name": lr_name,
    "lr_features": CANDIDATES[lr_name][1],
    "importances": {k: float(v) for k, v in importances.items()},
    "labels": LABELS,
    "time_test": time_result,
    "checks": checks,
    "gb_tuned_params": GB_TUNED,
}
with open(os.path.join(HERE, "meta.json"), "w") as f:
    json.dump(meta, f, indent=1)
print("Saved rf_model.joblib (best model), log_model.joblib, test_data.csv, meta.json to", HERE)