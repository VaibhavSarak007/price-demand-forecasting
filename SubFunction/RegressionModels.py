"""
Regression pipeline for Price Estimation and Demand Forecasting.

Same two datasets and the same feature ideas as get_data.py (time features,
price/competitor features), but with light, fast regression models:
    Linear Regression, Decision Tree, Random Forest, Gradient Boosting.
The most accurate model (highest R² on the test set) is saved for each task.
"""
import json
import os
import time

import joblib
import sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILES = {
    1: os.path.join(BASE_DIR, "Dataset", "Dataset1", "retail_store_inventory.csv"),
    2: os.path.join(BASE_DIR, "Dataset", "Dataset2", "retail_price.csv"),
}
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

DATASET_NAMES = {1: "Dataset 1 - Retail Store Inventory (daily)",
                 2: "Dataset 2 - Retail Price Optimization (monthly)"}

# For every task: the target column and the columns that must NOT be used as
# inputs (the target itself + columns that would leak the answer).
TASKS = {
    1: {
        "price": {"label": "Price Estimation", "target": "Price", "unit": "$",
                  "drop": ["Price", "Demand Forecast"]},
        "demand": {"label": "Demand Forecasting", "target": "Demand Forecast",
                   "unit": "units",
                   "drop": ["Demand Forecast", "Units Sold", "Inventory Level"]},
    },
    2: {
        "price": {"label": "Price Estimation", "target": "unit_price", "unit": "$",
                  "drop": ["unit_price", "total_price", "qty", "s"]},
        "demand": {"label": "Demand Forecasting", "target": "qty", "unit": "units",
                   "drop": ["qty", "total_price", "s"]},
    },
}

# Raw columns the user types in on the prediction screen
# (date columns are typed as a date; derived features are computed from it)
DATE_COL = {1: "Date", 2: "month_year"}
DATE_FORMAT = {1: "%Y-%m-%d", 2: "%d-%m-%Y"}


# --------------------------------------------------------------------------
# Data loading + feature engineering
# --------------------------------------------------------------------------
def load_raw(db):
    path = DATA_FILES[db]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {path}\nRun 'python generate_dummy_data.py' "
            f"or place the Kaggle CSV there.")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def add_features(df, db):
    """Feature extraction (time-based features), same idea as get_data.py."""
    df = df.copy()
    date_col = DATE_COL[db]
    dt = pd.to_datetime(df[date_col], format=DATE_FORMAT[db], errors="coerce")
    if db == 1:
        df["day"] = dt.dt.day
        df["month"] = dt.dt.month
        df["year"] = dt.dt.year
        df["week"] = dt.dt.isocalendar().week.astype("Int64").astype(float)
        df["day_of_week"] = dt.dt.dayofweek
        df["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(int)
    else:
        df["month"] = dt.dt.month.fillna(df.get("month", 1))
        df["year"] = dt.dt.year.fillna(df.get("year", 2017))
        df["is_peak_season"] = df["month"].isin([11, 12, 1, 6, 7]).astype(int)
        # price features based on competitor prices
        comp_cols = [c for c in ["comp_1", "comp_2", "comp_3"] if c in df.columns]
        if comp_cols:
            df["avg_comp_price"] = df[comp_cols].mean(axis=1)
    df = df.drop(columns=[date_col])
    return df


def load_dataset(db):
    """Returns (raw dataframe, dataframe with features), sorted by date."""
    raw = load_raw(db)
    dt = pd.to_datetime(raw[DATE_COL[db]], format=DATE_FORMAT[db], errors="coerce")
    raw = raw.iloc[np.argsort(dt.values, kind="stable")].reset_index(drop=True)
    return raw, add_features(raw, db)


def split_columns(X):
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return cat_cols, num_cols


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=3,
                                               random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=18,
                                               min_samples_leaf=2, n_jobs=-1,
                                               random_state=42),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=400,
                                                           learning_rate=0.06,
                                                           random_state=42),
    }


def build_pipeline(model, cat_cols, num_cols):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    return Pipeline([("prep", pre), ("model", model)])


def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE (%)": float(mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100),
        "R2": float(r2_score(y_true, y_pred)),
    }


def feature_importance(pipe, top=15):
    model = pipe.named_steps["model"]
    names = pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(np.ravel(model.coef_))
    else:
        return []
    order = np.argsort(imp)[::-1][:top]
    total = float(np.sum(imp)) or 1.0
    return [(names[i], float(imp[i] / total)) for i in order]


def train_task(db, task, log=print):
    cfg = TASKS[db][task]
    raw, df = load_dataset(db)
    y = df[cfg["target"]].astype(float)
    X = df.drop(columns=[c for c in cfg["drop"] if c in df.columns])
    cat_cols, num_cols = split_columns(X)

    # time-ordered split (no shuffling) -> last 20% is the test set
    cut = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]

    results, fitted = {}, {}
    for name, model in get_models().items():
        t0 = time.time()
        pipe = build_pipeline(model, cat_cols, num_cols)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        m = evaluate(y_test, pred)
        m["Train time (s)"] = round(time.time() - t0, 2)
        results[name] = m
        fitted[name] = (pipe, pred)
        log(f"   {name:<18} R2={m['R2']:.4f}  MAE={m['MAE']:.3f}  "
            f"MAPE={m['MAPE (%)']:.2f}%  ({m['Train time (s)']}s)")

    best = max(results, key=lambda k: results[k]["R2"])
    best_pipe, best_pred = fitted[best]

    # input form defaults/options for the Streamlit prediction screen
    raw_inputs = [c for c in raw.columns if c not in cfg["drop"]]
    options, defaults = {}, {}
    for c in raw_inputs:
        if c == DATE_COL[db]:
            continue
        if not pd.api.types.is_numeric_dtype(raw[c]):
            options[c] = sorted(raw[c].dropna().astype(str).unique().tolist())
            defaults[c] = raw[c].mode().iloc[0]
        else:
            defaults[c] = float(raw[c].median())
            options[c] = (float(raw[c].min()), float(raw[c].max()),
                          bool(pd.api.types.is_integer_dtype(raw[c])))

    n = min(300, len(y_test))
    bundle = {
        "dataset": db, "task": task, "config": cfg, "best_model": best,
        "pipeline": best_pipe, "metrics": results,
        "feature_columns": list(X.columns), "raw_inputs": raw_inputs,
        "options": options, "defaults": defaults,
        "test_actual": y_test.values[-n:].tolist(),
        "test_pred": np.asarray(best_pred)[-n:].tolist(),
        "importance": feature_importance(best_pipe),
        "n_train": len(X_train), "n_test": len(X_test),
        "sklearn_version": sklearn.__version__,
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(bundle, os.path.join(MODEL_DIR, f"dataset{db}_{task}.joblib"))
    log(f"   --> Best model: {best} (saved)")
    return bundle


def train_all(log=print):
    summary = {}
    for db in (1, 2):
        for task in ("price", "demand"):
            log(f"[Dataset {db}] {TASKS[db][task]['label']} "
                f"(target: {TASKS[db][task]['target']})")
            b = train_task(db, task, log)
            summary[f"dataset{db}_{task}"] = {"best_model": b["best_model"],
                                              "metrics": b["metrics"]}
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def load_bundle(db, task):
    """Returns the saved model bundle, or None if missing / saved with another
    scikit-learn version (then the models simply need to be retrained)."""
    path = os.path.join(MODEL_DIR, f"dataset{db}_{task}.joblib")
    if not os.path.exists(path):
        return None
    try:
        bundle = joblib.load(path)
    except Exception:
        return None
    if bundle.get("sklearn_version") != sklearn.__version__:
        return None
    return bundle


def models_ready():
    return all(load_bundle(db, t) is not None
               for db in (1, 2) for t in ("price", "demand"))


def predict(bundle, raw_rows):
    """raw_rows: DataFrame with the raw dataset columns (like the CSV)."""
    db = bundle["dataset"]
    df = raw_rows.copy()
    df.columns = [c.strip() for c in df.columns]
    df = add_features(df, db)
    for c in bundle["feature_columns"]:
        if c not in df.columns:
            df[c] = bundle["defaults"].get(c, 0)
    X = df[bundle["feature_columns"]]
    pred = bundle["pipeline"].predict(X)
    return np.clip(pred, 0, None)


def detect_dataset(df):
    """1 = Retail Store Inventory format, 2 = Retail Price format."""
    cols = {c.strip() for c in df.columns}
    return 1 if "Product ID" in cols else 2


def predict_price_demand(db, rows, bundles=None):
    """Predicts price first, then uses the predicted price to forecast demand.
    Returns (price_array, demand_array)."""
    if bundles is None:
        bundles = {t: load_bundle(db, t) for t in ("price", "demand")}
    pb, dbd = bundles["price"], bundles["demand"]
    missing = [c for c in pb["raw_inputs"] if c not in rows.columns]
    if missing:
        raise ValueError(f"Missing columns in file: {missing}")
    price = predict(pb, rows[pb["raw_inputs"]])
    rows2 = rows[pb["raw_inputs"]].copy()
    rows2[TASKS[db]["price"]["target"]] = price
    demand = predict(dbd, rows2)
    return price, demand
