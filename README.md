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

We focus on **recall, precision, and F1** instead of accuracy. A model that always says "alive" gets about 99% accuracy on the test set but catches zero bankruptcies.

## Results

Test set: 1,795 companies (15,694 company-years, 139 of them failures). Threshold = 0.40.

| Model | Recall | Precision | F1 | ROC AUC | Avg. precision |
|---|---|---|---|---|---|
| Baseline (always alive) | 0.00 | 0.00 | 0.00 | 0.50 | 0.009 |
| Logistic regression | 0.96 | 0.01 | 0.03 | 0.80 | 0.062 |
| **Random forest (tuned)** | **0.24** | **0.18** | **0.20** | **0.88** | **0.154** |

**The random forest is our best model.** It ranks risky companies much better than logistic regression (ROC AUC 0.88 vs. 0.80), and its average precision is about 17 times higher than random guessing (0.154 vs. 0.009). At the 0.40 threshold it catches 33 of 139 failures with 151 false alarms.

Logistic regression catches almost every failure at this threshold, but only because it flags 59% of all company-years, so almost all of its alerts are false alarms.

**Top features (random forest):** market value, net income, retained earnings, EBIT, and total liabilities. In the logistic regression, a lower market value and lower current assets raise the risk, and higher current liabilities raise it too.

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

## The app

The Streamlit app lets you:

- **Predict:** pick a company from the test set and see its predicted risk next to what actually happened
- **What if:** change a company's top financial numbers and watch the risk change
- **Model performance:** move the decision threshold and see recall, precision, and the confusion matrix update
- **Explore:** see how rare bankruptcy is and which features matter most

**Live app:** [add link]

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | What it is |
|---|---|
| `TestRun.py` | Full pipeline: cleaning, relabeling, splitting, training, evaluation, and tuning |
| `make_figures.py` | Makes the presentation figures in `figures/` |
| `app.py` | Streamlit app |
| `rf_model.joblib`, `log_model.joblib` | Trained models |
| `test_data.csv` | Held-out test companies used by the app |
| `meta.json` | Decision threshold and feature list |
| `rf_feature_importance.csv`, `lr_coefficients.csv` | Feature importance results |

The original Kaggle CSV is not included. Download it from the link above and put it in this folder to rerun `TestRun.py` or `make_figures.py`.

## Limitations

- Only uses financial data, so it doesn't account for things like industry, management, the economy, or news
- Failures are very rare (0.77% of rows), so even the best model gives a lot of false alarms
- "Final year in the data" is our stand-in for the bankruptcy year, since the dataset doesn't give exact dates
- The 0.40 threshold was tuned for the random forest, so it doesn't show logistic regression at its best
- Company names are anonymized, so predictions can't be checked against real events
- The split is by company, not by time, so this doesn't test predicting future years
- Many features overlap (EBIT, EBITDA, gross profit), so individual logistic regression weights should be read carefully

*This is a student project and not financial advice.*
