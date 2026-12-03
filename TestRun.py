import pandas as pd #import pandas library for data manipulation and analysis
import numpy as np
df = pd.read_csv("/Users/aahankar/Documents/BDAA/american_bankruptcy.csv") # read the CSV file into a DataFrame

print(df.shape) #print the shape of the DataFrame (number of rows and columns)
print(df.head()) #print the first 5 rows of the DataFrame
print(df.dtypes) #print the data types of each column
print(df.describe()) #print summary statistics of the DataFrame
print(df.isnull().sum()) #print the number of missing values in each column
print(df.duplicated().sum()) #print the number of duplicate rows

print((df["X9"] == df["X16"]).all()) #print whether all values in column X9 are equal to those in column X16

df = df.drop(columns=["X16"]) #drop the column X16 from the DataFrame since the values are the same as in column X9
print(df.shape)   # should now be (78682, 20)

df["status_label"] = df["status_label"].map({"alive": 0, "failed": 1}) # map the status labels to binary values, 0 being "alive" and 1 being "failed"

HORIZON = 1  # only a failed company's final year counts as "failed"

df["failed_company"] = df["status_label"]  # keep original company-level label
last_year = df.groupby("company_name")["year"].transform("max")
df["status_label"] = ((df["failed_company"] == 1) & (df["year"] > last_year - HORIZON)).astype(int)

print(df["status_label"].value_counts())



print(df["status_label"].value_counts()) #print the count of each unique value in the "status_label" column
print(df["status_label"].isnull().sum()) #print the number of missing values in the "status_label" column

import sklearn
from sklearn.model_selection import GroupShuffleSplit #import GroupShuffleSplit which is a tool that allows to split data into training and test sets while making sure each group is together, each company is a group

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42) # create an instance of GroupShuffleSplit with 1 split, 20% test size, and a random state for reproducibility 

train_idx, test_idx = next(gss.split(df, groups=df["company_name"])) # use the split method to generate indices for training and test sets, ensuring that all rows for a given company are in the same set

train_df = df.iloc[train_idx] # create the training set using the generated indices, it is the actual data that will be used to train the model
test_df = df.iloc[test_idx] # create the test set using the generated indices, it is the actual data that will be used to evaluate the model's performance

X_train = train_df.drop(columns=["company_name", "status_label", "failed_company"]) # create the feature set for training by dropping the "company_name" and "status_label" columns
y_train = train_df["status_label"] # create the target variable for training by selecting the "status_label" column
X_test = test_df.drop(columns=["company_name", "status_label", "failed_company"]) # create the feature set for testing by dropping the "company_name" and "status_label" columns
y_test = test_df["status_label"] # create the target variable for testing by selecting the "status_label" column

print(X_train.shape, X_test.shape) # print the shapes of the training and test feature sets
print(y_train.mean(), y_test.mean())   # print the mean of the target variable in the training and test sets to check for class balance

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

#Logistic Regression Model
log_model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)) # create a pipeline that first standardizes the features, class weight is balanced every failed count is worth 14x more, and a maximum of 1000 iterations
log_model.fit(X_train, y_train) #train the logistic regression model using the training feature set and target variable

#Random Forest Model
rf_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1) # create a random forest classifier with 200 trees, class weight is balanced every failed count is worth 14x more, a random state for reproducibility, and using all available cores for creating the trees
rf_model.fit(X_train, y_train) #train the random forest model using the training feature set and target variable

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier

from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_validate, cross_val_predict, GridSearchCV


# Baseline: always predicts "alive"
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

models = {
    "Baseline (always alive)": baseline,
    "Logistic regression": log_model,
    "Random forest": rf_model,
}

for name, model in models.items():
    preds = model.predict(X_test)
    print("=" * 50)
    print(name)
    print("=" * 50)
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, digits=3, zero_division=0))

print("\n" + "#" * 55 + "\nSTEP 7\n" + "#" * 55)

groups = train_df["company_name"]   # keeps each company in one CV fold
cv = GroupKFold(n_splits=5)

# ---- 7A. Cross-validation: fair comparison on the TRAINING data only ----
print("\n7A. 5-fold grouped cross-validation (training data only)")
for name, model in [("Logistic regression", log_model), ("Random forest", rf_model)]:
    scores = cross_validate(
        model, X_train, y_train, groups=groups, cv=cv,
        scoring=["recall", "precision", "f1"], n_jobs=-1
    )
    print(f"  {name}")
    for metric in ["recall", "precision", "f1"]:
        s = scores[f"test_{metric}"]
        print(f"    {metric:9s}: {s.mean():.3f} (± {s.std():.3f})")

# ---- 7B. Tune the random forest's settings (can take several minutes) ----
print("\n7B. Tuning random forest (9 combinations x 5 folds)...")
param_grid = {
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 5, 20],
}
search = GridSearchCV(RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=1),param_grid, scoring="f1", cv=cv, n_jobs=-1)
search.fit(X_train, y_train, groups=groups)
best_rf = search.best_estimator_      # already refit on all of X_train
print("  Best settings:", search.best_params_)
print("  Best CV F1   :", round(search.best_score_, 3))

# ---- 7C. Pick a decision threshold using out-of-fold predictions ----
print("\n7C. Choosing a threshold (training data only)")
oof_probs = cross_val_predict(
    best_rf, X_train, y_train, groups=groups, cv=cv,
    method="predict_proba", n_jobs=-1
)[:, 1]
thresholds = np.arange(0.10, 0.90, 0.05)
f1s = [f1_score(y_train, (oof_probs >= t).astype(int)) for t in thresholds]
best_t = float(thresholds[int(np.argmax(f1s))])
print(f"  Best threshold: {best_t:.2f} (CV F1 = {max(f1s):.3f})")

# ---- 7D. FINAL TEST: run once, report these numbers ----
print("\n7D. FINAL TEST - tuned random forest at threshold", round(best_t, 2))
test_probs = best_rf.predict_proba(X_test)[:, 1]
final_preds = (test_probs >= best_t).astype(int)
print(confusion_matrix(y_test, final_preds))
print(classification_report(y_test, final_preds, digits=3, zero_division=0))

# ---- 7E. Top features ----
print("\n7E. Top features")
rf_imp = (pd.Series(best_rf.feature_importances_, index=X_train.columns).sort_values(ascending=False))
print("  Random forest importances (higher = more useful):")
print(rf_imp.head(10).round(4).to_string())

coefs = log_model.named_steps["logisticregression"].coef_[0]
lr_imp = (pd.Series(coefs, index=X_train.columns).sort_values(key=abs, ascending=False))
print("\n  Logistic regression weights (+ raises risk, - lowers risk):")
print(lr_imp.head(10).round(4).to_string())

# Save results for the slides / website
rf_imp.to_csv("rf_feature_importance.csv", header=["importance"])
lr_imp.to_csv("lr_coefficients.csv", header=["coefficient"])
print("\nSaved rf_feature_importance.csv and lr_coefficients.csv")

# ---- Limitations (write these up with your results) ----
# - Uses only financial data: no industry, management, macroeconomy, lawsuits.
# - Failures are rare (~6.6%): expect modest precision / some false alarms.
# - Company IDs are anonymized, so predictions can't be checked against real events.
# - Data covers 1999-2018 and the split is by company, not time, so this doesn't
#   test predicting the future.
# - Many features overlap (EBIT, EBITDA, gross profit), so individual logistic
#   regression weights should be interpreted with caution.

import json
import os
import joblib
import sklearn

HERE = os.path.dirname(os.path.abspath(__file__))

joblib.dump(best_rf, os.path.join(HERE, "rf_model.joblib"), compress=3)
joblib.dump(log_model, os.path.join(HERE, "log_model.joblib"), compress=3)
test_df.to_csv(os.path.join(HERE, "test_data.csv"), index=False)

with open(os.path.join(HERE, "meta.json"), "w") as f:
    json.dump({"threshold": float(best_t), "features": list(X_train.columns)}, f)

print("Saved to:", HERE)
print("scikit-learn version:", sklearn.__version__)
