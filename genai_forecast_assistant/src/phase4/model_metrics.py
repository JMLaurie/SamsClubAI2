"""
Model comparison utilities for the forecast assistant.

The extended dataset has 388 total SKU-day rows, but only a subset has full
model-output fields. These helpers keep coverage explicit so dashboard metrics
and thesis results do not treat unscored rows as model evaluations.
"""
from __future__ import annotations

from math import sqrt
from typing import Any

import pandas as pd


MODEL_SPECS = {
    "Original": {
        "forecast": "fcst_unstandardized",
        "class": "unstd_class",
        "sales_lost": "original_fcst_sales_lost",
    },
    "Prophet": {
        "forecast": "prophet_fcst",
        "class": "prophet_class",
        "sales_lost": "prophet_fcst_sales_lost",
    },
    "XGBoost": {
        "forecast": "xgboost_fcst",
        "class": "xgboost_class",
        "sales_lost": "xgboost_fcst_sales_lost",
    },
    "Naive": {
        "forecast": "naive_fcst",
        "class": "naive_class",
        "sales_lost": "naive_fcst_sales_lost",
    },
}


def _available_mask(df: pd.DataFrame, forecast_col: str) -> pd.Series:
    flag = f"{forecast_col}_available"
    if flag in df.columns:
        return df[flag].fillna(False).astype(bool)
    return df[forecast_col].notna()


def scored_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with a selected model decision."""
    if "is_scored_row" in df.columns:
        return df[df["is_scored_row"].fillna(False).astype(bool)].copy()
    return df[df.get("selected_model", pd.Series(dtype=object)).notna()].copy()


def compute_model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute model-level accuracy, sales-impact, and coverage metrics."""
    rows: list[dict[str, Any]] = []
    total_rows = len(df)
    actual_col = "sum_scan_cnt"

    for model, spec in MODEL_SPECS.items():
        forecast_col = spec["forecast"]
        if forecast_col not in df.columns:
            continue
        mask = _available_mask(df, forecast_col) & df[actual_col].notna()
        eval_df = df.loc[mask, [actual_col, forecast_col, spec["sales_lost"]]].copy()
        if eval_df.empty:
            rows.append({
                "model": model,
                "coverage_rows": 0,
                "coverage_pct": 0.0,
                "mae_units": None,
                "rmse_units": None,
                "avg_sales_impact": None,
                "total_abs_sales_impact": None,
                "within_bounds_rate": None,
            })
            continue

        errors = eval_df[actual_col] - eval_df[forecast_col]
        sales_impact = eval_df[spec["sales_lost"]].fillna(0)
        rows.append({
            "model": model,
            "coverage_rows": int(len(eval_df)),
            "coverage_pct": round(len(eval_df) / max(total_rows, 1) * 100, 1),
            "mae_units": round(errors.abs().mean(), 2),
            "rmse_units": round(sqrt((errors ** 2).mean()), 2),
            "avg_sales_impact": round(sales_impact.mean(), 2),
            "total_abs_sales_impact": round(sales_impact.abs().sum(), 2),
            "within_bounds_rate": _within_bounds_rate(df.loc[mask]),
        })

    return pd.DataFrame(rows)


def compute_selection_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize selected model decisions for scored rows only."""
    scored = scored_rows(df)
    if scored.empty or "selected_model" not in scored.columns:
        return pd.DataFrame(columns=["model", "selected_rows", "selected_pct"])
    counts = scored["selected_model"].value_counts().rename_axis("model").reset_index(name="selected_rows")
    counts["selected_pct"] = (counts["selected_rows"] / len(scored) * 100).round(1)
    return counts


def compute_classification_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return classification counts by model."""
    records: list[dict[str, Any]] = []
    for model, spec in MODEL_SPECS.items():
        class_col = spec["class"]
        forecast_col = spec["forecast"]
        if class_col not in df.columns:
            continue
        mask = _available_mask(df, forecast_col) if forecast_col in df.columns else df[class_col].notna()
        counts = df.loc[mask, class_col].fillna("N/A").value_counts().to_dict()
        for cls in ["good", "under", "over", "insufficient", "unknown", "N/A"]:
            records.append({"model": model, "classification": cls, "count": int(counts.get(cls, 0))})
    return pd.DataFrame(records)


def compute_dataset_coverage(df: pd.DataFrame) -> dict[str, Any]:
    """Describe row coverage for public reporting."""
    scored = scored_rows(df)
    added_cols = {
        "date_str", "is_scored_row", "display_forecast", "consensus_class",
        "variance_units", "variance_pct", "severity",
    }
    added_cols.update({c for c in df.columns if c.endswith("_available")})
    source_columns = len([c for c in df.columns if c not in added_cols])
    date_range = None
    if "wanted_date" in df.columns and not df["wanted_date"].isna().all():
        date_range = (df["wanted_date"].min().date().isoformat(), df["wanted_date"].max().date().isoformat())
    return {
        "total_rows": int(len(df)),
        "scored_rows": int(len(scored)),
        "unscored_rows": int(len(df) - len(scored)),
        "scored_pct": round(len(scored) / max(len(df), 1) * 100, 1),
        "columns": int(source_columns),
        "engineered_columns": int(len(df.columns)),
        "date_range": date_range,
        "stores": int(df["store_nbr"].nunique()) if "store_nbr" in df.columns else 0,
        "items": int(df["scan_id"].nunique()) if "scan_id" in df.columns else 0,
    }


def _within_bounds_rate(df: pd.DataFrame) -> float | None:
    if "within_bounds" not in df.columns or df.empty:
        return None
    return round(df["within_bounds"].fillna(1).astype(int).mean() * 100, 1)
