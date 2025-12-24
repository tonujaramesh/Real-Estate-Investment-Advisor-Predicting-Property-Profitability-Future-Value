# train_save_models_quick.py
# Quick trainer: trains small classifier + regressor and saves to models/*.joblib
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
import joblib
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(r"C:\Project-7_Real Estate Investment Advisor Predicting Property Profitability & Future Value\7.Real_Estate")
CSV_PATH = PROJECT_ROOT / "india_housing_prices.csv"
OUT_DIR = PROJECT_ROOT / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading CSV:", CSV_PATH)
df = pd.read_csv(CSV_PATH, low_memory=False)

# Ensure target exists + numeric
if "Price_in_Lakhs" in df.columns:
    df["Price_in_Lakhs"] = df["Price_in_Lakhs"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    df["Price_in_Lakhs"] = pd.to_numeric(df["Price_in_Lakhs"], errors="coerce")
else:
    raise RuntimeError("Price_in_Lakhs column not found in CSV.")

# Drop rows missing target
df = df[df["Price_in_Lakhs"].notna()].reset_index(drop=True)

# Create a simple binary target if absent
if "good_investment" not in df.columns:
    df["good_investment"] = (df["Price_in_Lakhs"] < df["Price_in_Lakhs"].median()).astype(int)

# Use sample to speed up training (adjust if you want)
n_sample = min(20000, len(df))
df = df.sample(n=n_sample, random_state=42).reset_index(drop=True)
print("Using sample rows:", len(df))

# Prepare feature matrix X and targets
drop_cols = ["ID", "Price_in_Lakhs", "good_investment"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
y_clf = df["good_investment"]
y_reg = df["Price_in_Lakhs"]

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("Numeric cols:", len(numeric_cols), "Categorical cols:", len(cat_cols))

# Pipelines
num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

# Use sparse_output=False for modern sklearn versions
cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                     ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

preprocessor = ColumnTransformer([("num", num_pipe, numeric_cols), ("cat", cat_pipe, cat_cols)], remainder="drop")

clf_model = RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
reg_model = HistGradientBoostingRegressor(max_iter=100, max_depth=10, random_state=42)

clf_pipeline = Pipeline([("preprocessor", preprocessor), ("model", clf_model)])
reg_pipeline = Pipeline([("preprocessor", preprocessor), ("model", reg_model)])

# Train/test split
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)

print("Training classifier...")
clf_pipeline.fit(X_train_c, y_train_c)
print("Training regressor...")
reg_pipeline.fit(X_train_r, y_train_r)

# Save models
clf_path = OUT_DIR / "clf_pipeline.joblib"
reg_path = OUT_DIR / "reg_pipeline.joblib"
joblib.dump(clf_pipeline, clf_path)
joblib.dump(reg_pipeline, reg_path)

print("Saved classifier to:", clf_path)
print("Saved regressor to:", reg_path)
