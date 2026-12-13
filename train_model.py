"""Trains the heart disease model and saves it as model.pkl.

Run:  python train_model.py
"""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
# Same order as the form in app.py
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]

# "?" marks a missing value in the UCI file; those few rows are dropped
df = pd.read_csv(HERE / "data" / "processed.cleveland.data",
                 names=COLUMNS, na_values="?").dropna()

# Convert the UCI codes to the codes used by the dropdowns in app.py
df["cp"] = df["cp"].map({1: 0, 2: 1, 3: 2, 4: 3})
df["slope"] = df["slope"].map({1: 0, 2: 1, 3: 2})
df["thal"] = df["thal"].map({3: 0, 6: 1, 7: 2})
df["target"] = (df["target"] > 0).astype(int)   # 0 = no disease, 1 = disease

X = df[COLUMNS[:-1]].to_numpy()
y = df["target"].to_numpy()

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
cv = cross_val_score(model, X, y, cv=10)

print(f"Rows used: {len(df)}")
print(f"Test accuracy: {accuracy_score(y_test, pred):.1%}")
print(f"Recall (disease cases caught): {recall_score(y_test, pred):.1%}")
print(f"10-fold cross-validation accuracy: {cv.mean():.1%} (+/- {cv.std():.1%})")
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

model.fit(X, y)   # final model learns from all rows
with open(HERE / "model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved model.pkl")
