# U.S. Corporate Bankruptcy Prediction

**Team:** William Daniel, Aahan Kar, Saujas Patil, Kaushik Nallaigari
**Club:** Big Data Analytics Association (BDAA), The Ohio State University

## Goal

Use yearly financial data to predict if a U.S. company is about to fail (go bankrupt) or stay alive.

## Dataset

[American Companies Bankruptcy Prediction](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset) (Kaggle)

- 78,682 rows, where each row is one company in one year (1999–2018)
- 8,971 companies, and 609 of them (6.8%) eventually failed
- 18 financial features (X1–X18), like current assets, net income, EBIT, total liabilities, and retained earnings

## What we did

1. **Load and inspect the data.** No missing values or duplicate rows were found.
2. **Drop the duplicate column.** X16 was identical to X9, so we removed it.
3. **Fix the target.** The original data labels *every* year of a failed company as "failed," even years long before it went bankrupt. We relabeled it so only a failed company's **final year** counts as failed (1) and every other year is 0. That leaves 609 failed rows out of 78,682 (0.77%).
4. **Split by company.** 80% of companies for training and 20% for testing, so the same company is never in both sets.
5. **Train two models.** Logistic regression (with scaling) and a random forest, both using class weights because failures are so rare.
6. **Evaluate.** Precision, recall, F1-score, and a confusion matrix, compared against a baseline that always predicts alive.
7. **Refine.** 5-fold grouped cross-validation, tuning the random forest, and picking a decision threshold (0.40), then finding the most important features.

**Version 2 (`upgrade.py`):**

8. **Feature engineering.** Built 27 new features from the raw columns: 16 financial ratios (like retained earnings / assets, return on assets, and liabilities / assets), the Altman Z-score, and 10 year-over-year trends (like sales growth, the change in Z-score, and how many years in a row a company has lost money). Trends only use past years, never future ones.
9. **Compare 5 models.** Logistic regression and random forest on the raw columns, then logistic regression, random forest, and gradient boosting with the new features, all using 5-fold grouped cross-validation.
10. **Beat the classic formula.** Compared our models against the **Altman Z-score (1968)**, the standard bankruptcy formula from finance.
11. **Time-based test.** Trained only on 1999–2014 and predicted 2015–2018, to check whether the model can predict the future.

We focus on **recall, precision, and F1** instead of accuracy. A model that always says "alive" gets about 99% accuracy on the test set but catches zero bankruptcies.

## Results

Test set: 1,795 companies the models never saw (15,694 company-years, 139 of them failures).

We compare models with **average precision** (the area under the precision-recall curve), which measures how well a model ranks risky companies across every threshold. Random guessing scores 0.009.

| Model | CV avg. precision | Test avg. precision | Test ROC AUC |
|---|---|---|---|
| Random guess | — | 0.009 | 0.50 |
| Altman Z-score (1968 formula) | — | 0.023 | 0.77 |
| Logistic regression (raw) | 0.052 | 0.062 | 0.80 |
| Random forest (raw) | 0.177 | 0.157 | 0.89 |
| Logistic regression (ratios + trends) | 0.097 | 0.078 | 0.88 |
| **Random forest (ratios + trends)** | **0.204 ± 0.040** | **0.166** | **0.89** |
| **Gradient boosting (ratios + trends)** | **0.201 ± 0.053** | **0.195** | **0.90** |

**What we found:**

- **Feature engineering helped every model.** Adding ratios and trends raised cross-validated average precision for logistic regression (0.052 → 0.097) and the random forest (0.177 → 0.204), and gradient boosting with the new features scored highest on the test set (0.195, about 21× random guessing).
- **Our models beat the Altman Z-score by a wide margin** (0.195 vs. 0.023). The 1968 formula was built from manufacturing companies, while this data covers every industry over 20 years.
- **The random forest and gradient boosting are tied** in cross-validation (0.204 vs. 0.201, well within the ± spread). We picked the random forest as the app's main model by its cross-validation score, before looking at the test set.
- **It predicts the future.** Trained only on 1999–2014, the random forest predicted 2015–2018 with average precision **0.197** (20× random, vs. 0.026 for Altman) and ROC AUC **0.92**. At its threshold it caught **34%** of the 119 failures with **28%** precision (F1 0.31).

At its tuned threshold (0.28), the random forest catches 15% of test failures with 18% precision (F1 0.17). Moving the threshold trades catching more failures for more false alarms, which you can try in the app.

**Most important features (random forest, ratios + trends):** market value / liabilities, year, liabilities / assets, years in the data, current liabilities, market value growth, net income, the Altman Z-score, return on assets, and working capital / assets. Four of these are Altman Z-score ingredients or the Z-score itself.

<details>
<summary>Version 1 results (raw columns only, <code>TestRun.py</code>)</summary>

| Model | Recall | Precision | F1 | ROC AUC | Avg. precision |
|---|---|---|---|---|---|
| Baseline (always alive) | 0.00 | 0.00 | 0.00 | 0.50 | 0.009 |
| Logistic regression | 0.96 | 0.01 | 0.03 | 0.80 | 0.062 |
| Random forest (tuned) | 0.24 | 0.18 | 0.20 | 0.88 | 0.154 |

Threshold = 0.40.
</details>

## Figures

All figures are in the [`figures`](figures/) folder and are made by `make_figures.py`.

| Figure | What it shows |
|---|---|
| 1 | How rare bankruptcy is (companies and company-years) |
| 2 | Bankruptcies by year |
| 3 | Correlation heatmap of the financial features |
| 4 | Top features for healthy companies vs. failed companies |
| 5 | Warning signs in the years before a company's last report |
| 6 | Confusion matrices for both models |
| 7 | Precision-recall and ROC curves |
| 8 | Recall vs. precision as the threshold changes |
| 9 | Feature importance and logistic regression weights |
| 10 | Predicted risk for failed vs. other company-years |
| 11 | All models vs. the Altman Z-score (made by `upgrade.py`) |
| 12 | Precision-recall curves: best model vs. raw data vs. Altman (made by `upgrade.py`) |
| 13 | Most important features, engineered vs. raw (made by `upgrade.py`) |

## The app

The Streamlit app lets you:

- **Predict:** pick a company from the test set and see its predicted risk next to what actually happened
- **What if:** change a company's top financial numbers and watch the risk change
- **Model performance:** move the decision threshold and see recall, precision, and the confusion matrix update
- **Explore:** see how rare bankruptcy is and which features matter most

**Live app:** https://bankruptcy-prediction1.streamlit.app

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | What it is |
|---|---|
| `TestRun.py` | Version 1 pipeline: cleaning, relabeling, splitting, training, evaluation, and tuning on the raw columns |
| `upgrade.py` | Version 2 pipeline: ratios, trends, Altman Z-score, gradient boosting, and the time-based test. **Run this one to rebuild the app's models.** |
| `model_comparison.csv` | Cross-validation and test scores for every model |
| `make_figures.py` | Makes the presentation figures in `figures/` |
| `app.py` | Streamlit app |
| `rf_model.joblib`, `log_model.joblib` | Trained models |
| `test_data.csv` | Held-out test companies used by the app |
| `meta.json` | Decision threshold, feature lists, feature importance, and time-based test results |
| `rf_feature_importance.csv`, `lr_coefficients.csv` | Feature importance results |

The original Kaggle CSV is not included. Download it from the link above and put it in this folder to rerun `upgrade.py` or `make_figures.py`.

## Limitations

- Only uses financial data, so it doesn't account for things like industry, management, the economy, or news
- Failures are very rare (0.77% of rows), so even the best model gives a lot of false alarms
- "Final year in the data" is our stand-in for the bankruptcy year, since the dataset doesn't give exact dates
- The threshold was tuned for the random forest, so it doesn't show logistic regression at its best
- Company names are anonymized, so predictions can't be checked against real events
- **Year** is the 2nd most important feature, so the model partly learns which years had more bankruptcies (like 2001 and 2008). The time-based test suggests this doesn't hurt predicting new years, but it may not hold in a very different economy
- The random forest and gradient boosting weren't heavily tuned in version 2, so there's likely room to improve
- Many features overlap (EBIT, EBITDA, gross profit), so individual logistic regression weights should be read carefully

*This is a student project and not financial advice.*
