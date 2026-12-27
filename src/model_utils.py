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


def onset_report(df, y_pred):
    """How well a forecast warns of NEW Poor days (today is not Poor, tomorrow is).

    Persistence can never catch these, so this shows what a model adds.
    """
    y_pred = np.asarray(y_pred)
    not_poor_today = (df["today_class"] != POOR).to_numpy()
    onset = not_poor_today & (df["target"] == POOR).to_numpy()
    warned = not_poor_today & (y_pred == POOR)
    return {"new_poor_days": int(onset.sum()), "caught": int((onset & warned).sum()),
            "false_warnings": int((warned & ~onset).sum())}


def weekly_confusions(df, y_pred, date_col="date"):
    """One 3x3 confusion matrix (true x predicted) per calendar week."""
    week = pd.factorize(df[date_col].dt.to_period("W"))[0]
    true = pd.Categorical(df["target"], categories=CLASS_ORDER).codes
    pred = pd.Categorical(np.asarray(y_pred), categories=CLASS_ORDER).codes
    out = np.zeros((week.max() + 1, 3, 3))
    np.add.at(out, (week, true, pred), 1)
    return out


def macro_f1_from_confusion(cm):
    """Macro F1 from confusion matrices of shape (..., 3, 3); empty classes score 0."""
    hits = np.diagonal(cm, axis1=-2, axis2=-1)
    total = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(2 * hits, total, out=np.zeros_like(hits, dtype=float), where=total > 0).mean(axis=-1)


def bootstrap_macro_f1_difference(df, preds_a, preds_b, n_boot=2000, seed=0):
    """95% interval for macro F1 of A minus B, resampling whole weeks.

    Weeks are resampled because neighbouring days and stations are related.
    `preds_a` and `preds_b` are lists of predictions (one per random seed);
    scores are averaged over each list.
    """
    picks = np.random.default_rng(seed)
    a, b = ([weekly_confusions(df, p) for p in preds] for preds in (preds_a, preds_b))
    n_weeks = len(a[0])
    counts = picks.multinomial(n_weeks, np.full(n_weeks, 1 / n_weeks), size=n_boot)

    def mean_score(weekly, weights):
        return np.mean([macro_f1_from_confusion(np.tensordot(weights, w, axes=1)) for w in weekly], axis=0)

    once = np.ones((1, n_weeks))
    diff = mean_score(a, counts) - mean_score(b, counts)
    low, high = np.percentile(diff, [2.5, 97.5])
    return {"difference": float((mean_score(a, once) - mean_score(b, once))[0]),
            "low": float(low), "high": float(high)}
