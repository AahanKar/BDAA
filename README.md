# U.S. Corporate Bankruptcy Prediction

**Team:** William Daniel, Aahan Kar, Saujas Patil, Kaushik Nallaigari
**Club:** Big Data Analytics Association (BDAA), The Ohio State University

## Goal

Use yearly financial data to predict if a U.S. company will fail (go bankrupt) or stay alive.

## Dataset

[American Companies Bankruptcy Prediction](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset) (Kaggle)

- 78,682 rows, where each row is one company in one year (1999–2018)
- 18 financial features (X1–X18), like current assets, net income, EBIT, total liabilities, and retained earnings
- Only about 6.6% of rows are failed companies, so the data is very imbalanced

## What we did

1. **Load and inspect the data.** No missing values or duplicate rows were found.
2. **Drop the duplicate column.** X16 was identical to X9, so we removed it.
3. **Encode the target.** Changed `status_label` so alive is 0 and failed is 1.
4. **Split by company.** 80% of companies for training and 20% for testing, so the same company is never in both sets.
5. **Train two models.** Logistic regression (with scaling) and a random forest, both using class weights because failed companies are so rare.
6. **Evaluate.** Precision, recall, F1-score, and a confusion matrix, compared against a baseline that always predicts alive.
7. **Refine.** 5-fold grouped cross-validation, tuning the random forest, picking a better decision threshold, then finding the most important features.

We focus on **recall and F1** instead of accuracy. A model that always says "alive" already gets about 93% accuracy but catches zero bankruptcies.

## Results

| Model | Recall | Precision | F1 |
|---|---|---|---|
| Baseline (always alive) | 0.000 | 0.000 | 0.000 |
| Logistic regression | [__] | [__] | [__] |
| Random forest (tuned) | [__] | [__] | [__] |

Top features: [fill in from `rf_feature_importance.csv`]

## The app

The Streamlit app lets you:

- **Predict:** pick a company from the test set and see its predicted risk next to what actually happened
- **What if:** change a company's top financial numbers and watch the risk change
- **Model performance:** move the decision threshold and see recall, precision, and the confusion matrix update
- **Explore:** see how rare bankruptcy is and which features matter most

**Live app:** [add link after deploying]

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | What it is |
|---|---|
| `TestRun.py` | Full pipeline: cleaning, splitting, training, evaluation, and tuning |
| `app.py` | Streamlit app |
| `rf_model.joblib`, `log_model.joblib` | Trained models |
| `test_data.csv` | Held-out test companies used by the app |
| `meta.json` | Decision threshold and feature list |
| `rf_feature_importance.csv`, `lr_coefficients.csv` | Feature importance results |

## Limitations

- Only uses financial data, so it doesn't account for things like industry, management, the economy, or news
- Failed companies are rare, so the model still gives some false alarms
- Company names are anonymized, so predictions can't be checked against real events
- The split is by company, not by time, so this doesn't test predicting future years
- Many features overlap (EBIT, EBITDA, gross profit), so individual logistic regression weights should be read carefully

*This is a student project and not financial advice.*
