"""
phase6/integration_pipeline.py – ForecastAssistant orchestrator.
Integrates data ingestion, vector store, RAG pipeline, and health checks.
"""
from __future__ import annotations
import time
from pathlib import Path

import pandas as pd

from src.phase6.performance_monitor import PerformanceMonitor


class ForecastAssistant:
    """Top-level orchestrator for the GenAI Forecast Anomaly Assistant."""

    def __init__(self, pipeline, monitor: PerformanceMonitor, df: pd.DataFrame):
        self.pipeline = pipeline
        self.monitor  = monitor
        self._df      = df

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def build(cls, data_path: Path) -> "ForecastAssistant":
        from src.phase4.data_ingestion import load_data
        from src.phase4.vector_store   import load_store, build_store
        from src.phase4.rag_pipeline   import RAGPipeline
        from src.phase3.llm_config     import check_ollama_connection, get_llm

        df      = load_data(data_path)
        monitor = PerformanceMonitor()

        # Try to load existing vector store; build if missing
        store = load_store()
        if store is None:
            try:
                store = build_store(df)
            except Exception:
                store = None

        # Try to get LLM
        llm = get_llm() if check_ollama_connection() else None

        pipeline = RAGPipeline(vector_store=store, llm=llm)
        return cls(pipeline=pipeline, monitor=monitor, df=df)

    # ── Public API ────────────────────────────────────────────────────────────

    def chat(self, question: str) -> dict:
        t0     = time.time()
        result = self.pipeline.chat(question)
        self.monitor.log(question, time.time() - t0,
                         llm_used=result.get("llm_used", False))
        return result

    def explain(self, alert: dict) -> str:
        t0  = time.time()
        res = self.pipeline.explain(alert)
        self.monitor.log(f"explain:{alert.get('item','')}", time.time() - t0)
        return res

    def recommend(self, alert: dict) -> str:
        t0  = time.time()
        res = self.pipeline.recommend(alert)
        self.monitor.log(f"recommend:{alert.get('item','')}", time.time() - t0)
        return res

    def run_health_checks(self) -> list[dict]:
        checks = []

        # Data loaded?
        checks.append({
            "check":  "Data ingestion",
            "status": "PASS" if len(self._df) > 0 else "FAIL",
            "detail": f"{len(self._df)} rows loaded from CSV",
        })

        # Vector store?
        vs_ok = self.pipeline.vector_store is not None
        checks.append({
            "check":  "Vector store (FAISS)",
            "status": "PASS" if vs_ok else "WARN",
            "detail": "Index loaded" if vs_ok else "Not built — run Rebuild",
        })

        # LLM?
        llm_ok = self.pipeline.llm is not None
        checks.append({
            "check":  "LLM (Ollama)",
            "status": "PASS" if llm_ok else "WARN",
            "detail": "Connected" if llm_ok else "Offline — rule-based fallback active",
        })

        # Required columns?
        required = ["wanted_date", "sum_scan_cnt", "new_forecast",
                    "consensus_class", "within_bounds", "selected_model"]
        missing  = [c for c in required if c not in self._df.columns]
        checks.append({
            "check":  "Required columns",
            "status": "PASS" if not missing else "FAIL",
            "detail": "All present" if not missing else f"Missing: {missing}",
        })

        # Scored model-output rows?
        scored_rows = int(self._df.get("is_scored_row", pd.Series(dtype=bool)).sum())
        checks.append({
            "check": "Model-output coverage",
            "status": "PASS" if scored_rows > 0 else "FAIL",
            "detail": f"{scored_rows} scored rows available for model comparison",
        })

        return checks

    def system_status(self) -> dict:
        from src.phase4.model_metrics import compute_dataset_coverage, compute_model_metrics

        perf  = self.monitor.stats()
        items = self._df["item_desc"].unique().tolist() if "item_desc" in self._df.columns else []
        cls_counts = {}
        if "consensus_class" in self._df.columns:
            cls_counts = self._df["consensus_class"].value_counts().to_dict()
        anomaly_rows = int((self._df["within_bounds"] == 0).sum()) if "within_bounds" in self._df.columns else 0
        coverage = compute_dataset_coverage(self._df)
        return {
            "performance": perf,
            "data_summary": {
                "total_rows":   len(self._df),
                "scored_rows":  coverage["scored_rows"],
                "unscored_rows": coverage["unscored_rows"],
                "items":        items,
                "anomaly_rows": anomaly_rows,
                "class_counts": cls_counts,
                "model_metrics": compute_model_metrics(self._df).to_dict(orient="records"),
            },
        }
