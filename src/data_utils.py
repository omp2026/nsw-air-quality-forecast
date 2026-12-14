"""
Reusable data-loading and preparation functions for the NSW air quality project.

TECH3300 Assessment 3 - Group 3 (A3-G03-EN-CL-TAB)

Each function takes arguments (file path, column names, thresholds, dates) so it
can be reused with other daily, station-based tabular air quality data, for
example data from another state or another set of NSW stations.
"""

import numpy as np
import pandas as pd

# Default column names for the NSW Air Quality API export used in this project
POLLUTANT_COLS = ["PM2.5_ugm3", "PM10_ugm3", "NO2_pphm", "OZONE_pphm", "CO_ppm", "SO2_pphm"]
CATEGORY_COL = "site_AQC"

# Mapping from the five official NSW categories to the three project classes
DEFAULT_CLASS_MAP = {
    "GOOD": "Good",
    "FAIR": "Fair",
    "POOR": "Poor or worse",
    "VERY POOR": "Poor or worse",
    "EXTREMELY POOR": "Poor or worse",
}
CLASS_ORDER = ["Good", "Fair", "Poor or worse"]


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def load_raw_data(path, date_col="date", date_format="%Y-%m-%d"):
    """Load the raw CSV without hiding any data-quality problems.

    Only truly empty cells become NaN. Text such as "N/A" is kept as text so
    the inconsistent missing-value labels can be found and reported later.

    Parameters
    ----------
    path : str or Path
        Location of the CSV file.
    date_col : str
        Name of the date column to parse.
    date_format : str
        Expected date format. Rows that do not match become NaT.

    Returns
    -------
    pandas.DataFrame
    """
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df[date_col] = pd.to_datetime(df[date_col], format=date_format, errors="coerce")
    return df


def data_quality_report(df, numeric_cols, category_col=CATEGORY_COL):
    """Summarise missing values, negative readings and category labels.

    Returns a DataFrame with one row per numeric column, and prints the
    raw category labels (including inconsistent ones such as "N/A").
    """
    rows = []
    for col in numeric_cols:
        values = df[col]
        rows.append({
            "column": col,
            "missing_%": round(values.isna().mean() * 100, 1),
            "negative_count": int((values < 0).sum()),
            "min": values.min(),
            "median": values.median(),
            "max": values.max(),
        })
    print("Raw category labels:")
    print(df[category_col].value_counts(dropna=False).to_string())
    return pd.DataFrame(rows).set_index("column")


# --------------------------------------------------------------------------
# 2. Cleaning
# --------------------------------------------------------------------------
def clean_category_labels(df, category_col=CATEGORY_COL, missing_labels=("N/A", "NA", "")):
    """Standardise category text and turn missing-value labels into NaN."""
    df = df.copy()
    labels = df[category_col]
    labels = labels.where(labels.isna(), labels.astype(str).str.strip().str.upper())
    labels = labels.where(~labels.isin([m.upper() for m in missing_labels]), np.nan)
    df[category_col] = labels
    return df


def remove_negative_readings(df, numeric_cols):
    """Concentrations cannot be negative, so negative readings become NaN.

    Returns the cleaned DataFrame and a Series counting values changed per column.
    """
    df = df.copy()
    counts = {}
    for col in numeric_cols:
        mask = df[col] < 0
        counts[col] = int(mask.sum())
        df.loc[mask, col] = np.nan
    return df, pd.Series(counts, name="negatives_set_to_NaN")


def drop_sparse_columns(df, numeric_cols, max_missing=0.5):
    """Drop numeric columns missing in more than `max_missing` of rows.

    Returns the DataFrame, the kept columns and the dropped columns.
    """
    share = df[numeric_cols].isna().mean()
    dropped = share[share > max_missing].index.tolist()
    kept = [c for c in numeric_cols if c not in dropped]
    return df.drop(columns=dropped), kept, dropped


def flag_outliers_iqr(df, col, k=3.0):
    """Flag values above Q3 + k*IQR. Values are flagged, not removed,
    because extreme readings (e.g. bushfire smoke) are real events."""
    q1, q3 = df[col].quantile([0.25, 0.75])
    upper = q3 + k * (q3 - q1)
    return df[col] > upper, upper


def impute_by_station(df, numeric_cols, train_end, site_col="site_id",
                      date_col="date", ffill_limit=2):
    """Fill gaps without using future information.

    1. Forward-fill short gaps (up to `ffill_limit` days) within each station.
    2. Fill remaining gaps with the station median calculated from the
       training period only (dates <= train_end), so test data never
       influences the values used to fill gaps.
    3. Anything still missing (a station that never measured that pollutant)
       gets the overall training median, plus a 0/1 indicator column so the
       model knows the value was not measured.
    """
    df = df.sort_values([site_col, date_col]).copy()
    train_mask = df[date_col] <= pd.Timestamp(train_end)
    for col in numeric_cols:
        df[f"{col}_was_missing"] = df[col].isna().astype(int)
        df[col] = df.groupby(site_col)[col].ffill(limit=ffill_limit)
        station_median = df[train_mask].groupby(site_col)[col].median()
        df[col] = df[col].fillna(df[site_col].map(station_median))
        df[col] = df[col].fillna(df.loc[train_mask, col].median())
    return df


# --------------------------------------------------------------------------
# 3. Features and target
# --------------------------------------------------------------------------
def southern_season(month):
    """Map a month number to an Australian (southern hemisphere) season."""
    return {12: "Summer", 1: "Summer", 2: "Summer",
            3: "Autumn", 4: "Autumn", 5: "Autumn",
            6: "Winter", 7: "Winter", 8: "Winter"}.get(month, "Spring")


def add_features_and_target(df, lag_cols, rolling_col, category_col=CATEGORY_COL,
                            class_map=None, site_col="site_id", date_col="date",
                            rolling_window=3):
    """Create calendar, lag and rolling features plus the next-day target.

    - today_class: today's category mapped to the project classes
    - <col>_lag1: yesterday's value of each column in `lag_cols`
    - <rolling_col>_roll<N>: mean over the last N days (including today)
    - target: the station's class on the NEXT calendar day. If the next
      row is not exactly one day later, the target is left empty.
    """
    class_map = class_map or DEFAULT_CLASS_MAP
    df = df.sort_values([site_col, date_col]).copy()
    by_site = df.groupby(site_col)

    df["today_class"] = df[category_col].map(class_map).fillna("Missing")
    df["month"] = df[date_col].dt.month
    df["day_of_week"] = df[date_col].dt.day_name()
    df["season"] = df["month"].map(southern_season)

    for col in lag_cols:
        df[f"{col}_lag1"] = by_site[col].shift(1)
    df[f"{rolling_col}_roll{rolling_window}"] = (
        by_site[rolling_col].transform(lambda s: s.rolling(rolling_window, min_periods=1).mean())
    )

    next_date = by_site[date_col].shift(-1)
    next_class = by_site[category_col].shift(-1).map(class_map)
    is_next_day = (next_date - df[date_col]) == pd.Timedelta(days=1)
    df["target"] = next_class.where(is_next_day)
    return df


# --------------------------------------------------------------------------
# 4. Splitting
# --------------------------------------------------------------------------
def time_split(df, train_end, val_end, date_col="date", target_col="target"):
    """Split by date so the model is always tested on later data.

    Rows without a target are removed. Returns (train, validation, test).
    """
    df = df.dropna(subset=[target_col])
    train = df[df[date_col] <= pd.Timestamp(train_end)]
    val = df[(df[date_col] > pd.Timestamp(train_end)) & (df[date_col] <= pd.Timestamp(val_end))]
    test = df[df[date_col] > pd.Timestamp(val_end)]
    return train, val, test


def prepare_dataset(path, train_end="2022-12-31", max_missing=0.5):
    """Run the full preparation pipeline in one call.

    Returns the prepared DataFrame and a dict describing what was done.
    """
    raw = load_raw_data(path)
    df = clean_category_labels(raw)
    df, neg_counts = remove_negative_readings(df, POLLUTANT_COLS)
    df, kept, dropped = drop_sparse_columns(df, POLLUTANT_COLS, max_missing)
    df = impute_by_station(df, kept, train_end)
    lag_cols = [c for c in ["PM2.5_ugm3", "PM10_ugm3", "OZONE_pphm"] if c in kept]
    df = add_features_and_target(df, lag_cols=lag_cols, rolling_col="PM2.5_ugm3")
    info = {"negatives_removed": neg_counts, "kept_pollutants": kept,
            "dropped_pollutants": dropped, "lag_cols": lag_cols}
    return df, info
