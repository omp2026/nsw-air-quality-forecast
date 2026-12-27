"""
Reusable modelling and evaluation functions, shared by every model in the
project so that they are all compared on the same rows and the same metrics.

TECH3300 Assessment 3 - Group 3 (A3-G03-EN-CL-TAB)
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data_utils import CLASS_ORDER, prepare_dataset

FEATURES_CAT = ["site_name", "region", "season", "month", "day_of_week", "today_class"]
POOR = "Poor or worse"


def load_model_data(path, train_end="2022-12-31", exclude_sites=()):
    """Prepare the data exactly as notebook 01 does.

    Returns (df, numeric_features). `train_end` controls which rows the
    imputation medians come from, so pass the end of the training period.
    """
    df, info = prepare_dataset(path, train_end=train_end)
    lags = [f"{c}_lag1" for c in info["lag_cols"]]
    kept = info["kept_pollutants"]
    df = df.dropna(subset=lags)
    df = df[~df["site_name"].isin(exclude_sites)]
    return df, kept + [f"{c}_was_missing" for c in kept] + lags + ["PM2.5_ugm3_roll3"]


def persistence_forecast(df, fallback="Good"):
    """Benchmark: tomorrow's class = today's class.

    `fallback` (the most common class) is used when today has no category.
    """
    return df["today_class"].replace("Missing", fallback)


def make_random_forest(numeric_features, categorical_features=FEATURES_CAT, seed=42, **params):
    """One-hot encode the categories and fit a class-weighted random forest."""
    encode = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical_features)),
        ("num", "passthrough", list(numeric_features)),
    ])
    settings = {"n_estimators": 200, "class_weight": "balanced_subsample",
                "n_jobs": -1, "random_state": seed, **params}
    return Pipeline([("encode", encode), ("forest", RandomForestClassifier(**settings))])


def one_vs_rest_auc(y_true, y_prob, classes):
    """ROC-AUC of each class against the rest, in CLASS_ORDER.

    `y_prob` has one column per entry of `classes` (e.g. model.classes_).
    A class with no days, or every day, has no defined AUC and gives NaN.
    """
    y_true, y_prob, classes = np.asarray(y_true), np.asarray(y_prob), list(classes)
    aucs = {}
    for c in CLASS_ORDER:
        is_c = y_true == c
        defined = is_c.any() and not is_c.all()
        aucs[c] = roc_auc_score(is_c, y_prob[:, classes.index(c)]) if defined else np.nan
    return pd.Series(aucs)


def evaluate(y_true, y_pred, y_prob=None, classes=None):
    """Return the measures named in the project proposal.

    Macro F1 is the main one because about 89% of days are Good, so accuracy
    alone looks high for a useless model. ROC-AUC needs class probabilities,
    so it is NaN for forecasts without them, such as persistence.
    """
    poor = {"labels": [POOR], "average": "macro", "zero_division": 0}
    recalls = recall_score(y_true, y_pred, labels=CLASS_ORDER, average=None, zero_division=np.nan)
    if y_prob is None:
        auc = pd.Series(np.nan, index=CLASS_ORDER)
    else:
        auc = one_vs_rest_auc(y_true, y_prob, classes)
    return {
        "macro_F1": f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0),
        "balanced_acc": np.nanmean(recalls),  # mean recall of the classes that occur
        "accuracy": accuracy_score(y_true, y_pred),
        "poor_recall": recall_score(y_true, y_pred, **poor),
        "poor_precision": precision_score(y_true, y_pred, **poor),
        "macro_AUC": auc.mean(skipna=False),
        "poor_AUC": auc[POOR],
        "poor_days": int((pd.Series(y_true) == POOR).sum()),
    }
