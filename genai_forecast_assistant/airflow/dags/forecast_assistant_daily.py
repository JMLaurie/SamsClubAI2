"""
Conceptual Airflow DAG for the Sam's Club Forecast Assistant.

This file is optional. It demonstrates how the project could be scheduled in a
production-like workflow without making Airflow a dependency of the Streamlit app.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from airflow.decorators import dag, task

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "_Clone__KPI_outcome_ext_fst_lh.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "daily_pipeline"


@dag(
    dag_id="forecast_assistant_daily",
    start_date=datetime(2026, 4, 1),
    schedule="0 2 * * *",
    catchup=False,
    tags=["forecasting", "genai", "decision-support"],
)
def forecast_assistant_daily():
    @task
    def validate_data_task():
        from src.phase6.daily_pipeline_tasks import validate_data

        return validate_data(DATA_PATH)

    @task
    def model_comparison_task():
        from src.phase6.daily_pipeline_tasks import summarize_model_comparison

        return summarize_model_comparison(DATA_PATH)

    @task
    def refresh_vector_store_task():
        from src.phase6.daily_pipeline_tasks import refresh_vector_store

        return refresh_vector_store(DATA_PATH, rebuild=True)

    @task
    def write_summary_task():
        from src.phase6.daily_pipeline_tasks import run_daily_pipeline

        return str(run_daily_pipeline(DATA_PATH, OUTPUT_DIR, rebuild_vector_store=False))

    validate_data_task() >> model_comparison_task() >> refresh_vector_store_task() >> write_summary_task()


forecast_assistant_daily()
