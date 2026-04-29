"""
Optional daily pipeline task functions.

These functions are intentionally plain Python so they can be called from an
Airflow DAG, a scheduled notebook job, or a local smoke test without requiring
Airflow in the main app environment.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.phase4.data_ingestion import DEFAULT_DATA_PATH, load_data
from src.phase4.model_metrics import (
    compute_dataset_coverage,
    compute_model_metrics,
    compute_selection_summary,
)


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "daily_pipeline"


def validate_data(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    df = load_data(Path(data_path))
    coverage = compute_dataset_coverage(df)
    if coverage["total_rows"] == 0:
        raise ValueError("No rows loaded from the daily forecast dataset.")
    if coverage["scored_rows"] == 0:
        raise ValueError("No scored model-output rows were found.")
    return coverage


def summarize_model_comparison(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    df = load_data(Path(data_path))
    metrics = compute_model_metrics(df)
    selection = compute_selection_summary(df)
    return {
        "metrics": metrics.to_dict(orient="records"),
        "selection": selection.to_dict(orient="records"),
    }


def refresh_vector_store(data_path: str | Path = DEFAULT_DATA_PATH, rebuild: bool = False) -> dict[str, Any]:
    df = load_data(Path(data_path))
    try:
        from src.phase4.vector_store import build_store, load_store, rebuild_store

        store = rebuild_store(df) if rebuild else load_store()
        if store is None:
            store = build_store(df)
        count = getattr(getattr(store, "index", None), "ntotal", None)
        return {"status": "ready", "documents": count or len(df)}
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}


def run_health_summary(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    coverage = validate_data(data_path)
    model_summary = summarize_model_comparison(data_path)
    return {
        "generated_at": datetime.utcnow().isoformat(),
        "coverage": coverage,
        "model_summary": model_summary,
    }


def run_daily_pipeline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    rebuild_vector_store: bool = False,
) -> Path:
    """Run the conceptual daily pipeline and save a JSON summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = run_health_summary(data_path)
    summary["vector_store"] = refresh_vector_store(data_path, rebuild=rebuild_vector_store)
    out = output_dir / f"daily_summary_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out
