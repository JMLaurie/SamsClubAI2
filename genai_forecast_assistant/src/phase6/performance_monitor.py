"""
phase6/performance_monitor.py – Latency tracking and query logging.
"""
from __future__ import annotations
import json
import time
from datetime import datetime
from pathlib import Path

LOG_DIR  = Path(__file__).parent.parent.parent / "outputs" / "logs"
LOG_FILE = LOG_DIR / "query_log.jsonl"


class PerformanceMonitor:
    def __init__(self):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self._queries: list[dict] = []

    def log(self, query: str, elapsed_sec: float, llm_used: bool = False,
            error: str = "") -> None:
        record = {
            "ts":          datetime.utcnow().isoformat(),
            "query":       query[:200],
            "elapsed_sec": round(elapsed_sec, 3),
            "llm_used":    llm_used,
            "error":       error,
        }
        self._queries.append(record)
        try:
            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception:
            pass

    def get_recent_queries(self, n: int = 10) -> list[dict]:
        return self._queries[-n:]

    def stats(self) -> dict:
        if not self._queries:
            return {"total_queries": 0, "avg_latency_sec": 0,
                    "p95_latency_sec": 0, "error_rate_pct": 0}
        latencies = [q["elapsed_sec"] for q in self._queries]
        errors    = sum(1 for q in self._queries if q.get("error"))
        sorted_l  = sorted(latencies)
        p95_idx   = max(0, int(len(sorted_l) * 0.95) - 1)
        return {
            "total_queries":   len(self._queries),
            "avg_latency_sec": round(sum(latencies) / len(latencies), 2),
            "p95_latency_sec": round(sorted_l[p95_idx], 2),
            "error_rate_pct":  round(errors / len(self._queries) * 100, 1),
        }

    def export_log(self) -> str:
        return str(LOG_FILE)
