"""
phase4/data_ingestion.py - CSV load and feature engineering for the
_Clone__KPI_outcome_ext_fst_lh.csv dataset.
"""
import pandas as pd
import numpy as np
from pathlib import Path


DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "_Clone__KPI_outcome_ext_fst_lh.csv"

# ── Column name mapping (new snake_case columns) ──────────────────────────────
REQUIRED_COLS = [
    "wanted_date", "store_nbr", "item_desc", "sum_scan_cnt", "sales",
    "fcst", "min_pres", "fcst_unstandardized", "min_pres_unstandardized",
    "lower_bound", "upper_bound", "new_forecast", "original_fcst_sales_lost",
    "selected_model", "selected_class", "prophet_class", "prophet_fcst",
    "prophet_fcst_sales_lost", "xgboost_class", "xgboost_fcst",
    "xgboost_fcst_sales_lost", "naive_class", "naive_fcst",
    "naive_fcst_sales_lost", "unstd_class", "within_bounds",
    "is_holiday", "is_weekend", "ClubsClosed",
    "week_before_holiday", "week_after_holiday",
    "day_before_holiday", "day_after_holiday",
    "anomaly_day_before", "count_anomalies_past_30_days",
    "explanations_struct_ai_safe", "explanations_summary_ai_safe",
    "target", "predicted",
]


def load_data(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load, clean, and engineer features from the KPI outcome CSV."""
    df = pd.read_csv(data_path, low_memory=False)
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from data: {missing}")

    # Parse date
    df["wanted_date"] = pd.to_datetime(df["wanted_date"], utc=True, errors="coerce")
    df["wanted_date"] = df["wanted_date"].dt.tz_convert(None)  # strip tz for Streamlit
    df = df.sort_values("wanted_date").reset_index(drop=True)

    # Formatted display date
    df["date_str"] = df["wanted_date"].dt.strftime("%Y-%m-%d")

    # Preserve model-output coverage before filling display values.
    model_output_cols = [
        "new_forecast", "prophet_fcst", "xgboost_fcst", "naive_fcst",
        "selected_model", "target", "predicted", "within_bounds",
    ]
    availability = pd.DataFrame(
        {f"{col}_available": df[col].notna() for col in model_output_cols},
        index=df.index,
    )
    df = pd.concat([df, availability], axis=1)
    df["is_scored_row"] = df["selected_model"].notna() & df["new_forecast"].notna()

    # ── Derived columns ───────────────────────────────────────────────────────

    # consensus_class: use selected_class if available, else derive
    if "selected_class" in df.columns:
        df["consensus_class"] = df["selected_class"].fillna("good")
    else:
        df["consensus_class"] = "good"

    # Display forecast keeps the UI usable for unscored future rows.
    df["display_forecast"] = df["new_forecast"].fillna(df["fcst_unstandardized"])

    # variance_units: actual - selected/display forecast
    df["variance_units"] = df["sum_scan_cnt"] - df["display_forecast"]

    # variance_pct
    denom = df["display_forecast"].replace(0, np.nan)
    df["variance_pct"] = (df["variance_units"] / denom * 100).fillna(0)

    # severity: based on variance_pct and sales impact
    def _severity(row):
        vp  = abs(row.get("variance_pct", 0))
        gap = abs(row.get("original_fcst_sales_lost", 0))
        if vp > 50 or gap > 1000:
            return "Critical"
        if vp > 30 or gap > 500:
            return "High"
        if vp > 15 or gap > 100:
            return "Medium"
        return "Low"

    df["severity"] = df.apply(_severity, axis=1)

    # sales_per_unit: already in data but ensure it's present
    if "sales_per_unit" not in df.columns:
        df["sales_per_unit"] = (df["sales"] / df["sum_scan_cnt"].replace(0, np.nan)).fillna(0)

    # Fill nulls in key columns
    for col in ["prophet_class", "xgboost_class", "naive_class", "unstd_class"]:
        if col in df.columns:
            df[col] = df[col].fillna("N/A")
    df["selected_model"] = df["selected_model"].fillna("Unscored")
    df["selected_class"] = df["selected_class"].fillna(df["consensus_class"])

    df["within_bounds"] = df["within_bounds"].fillna(1).astype(int)
    df["is_holiday"]    = df["is_holiday"].fillna(0).astype(int)
    df["is_weekend"]    = df["is_weekend"].fillna(0).astype(int)
    df["ClubsClosed"]   = df["ClubsClosed"].fillna(0).astype(int)

    for col in ["original_fcst_sales_lost", "new_forecast", "fcst_unstandardized",
                "prophet_fcst_sales_lost", "xgboost_fcst_sales_lost", "naive_fcst_sales_lost"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df
