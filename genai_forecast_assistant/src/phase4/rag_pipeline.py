"""
phase4/rag_pipeline.py – RAG QA, explanation, and recommendation pipeline.
"""
from __future__ import annotations
import time
from pathlib import Path

import pandas as pd


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline wrapping FAISS + LLM."""

    def __init__(self, vector_store=None, llm=None):
        self.vector_store  = vector_store
        self.llm           = llm
        self._history: list[dict] = []

    def clear_history(self):
        self._history.clear()

    def _retrieve(self, query: str, k: int = 5) -> list:
        if self.vector_store is None:
            return []
        try:
            return self.vector_store.similarity_search(query, k=k)
        except Exception:
            return []

    def _context_str(self, docs: list) -> str:
        from src.phase3.context_summarizer import summarise_context
        return summarise_context(docs)

    def _history_str(self) -> str:
        lines = []
        for m in self._history[-6:]:  # keep last 3 turns
            lines.append(f"{m['role'].capitalize()}: {m['content']}")
        return "\n".join(lines)

    # ── Public methods ────────────────────────────────────────────────────────

    def chat(self, question: str) -> dict:
        t0   = time.time()
        docs = self._retrieve(question)
        ctx  = self._context_str(docs)

        if self.llm:
            from src.phase3.prompt_library import CONVERSATIONAL_PROMPT
            prompt = CONVERSATIONAL_PROMPT.format(
                context=ctx,
                history=self._history_str(),
                question=question,
            )
            try:
                answer   = self.llm(prompt)
                llm_used = True
            except Exception as e:
                answer   = self._rule_based_answer(question, ctx)
                llm_used = False
        else:
            answer   = self._rule_based_answer(question, ctx)
            llm_used = False

        self._history.append({"role": "user",      "content": question})
        self._history.append({"role": "assistant",  "content": answer})

        return {
            "answer":      answer,
            "sources":     [{"content": d.page_content} for d in docs],
            "elapsed_sec": round(time.time() - t0, 2),
            "llm_used":    llm_used,
        }

    def explain(self, alert: dict) -> str:
        t0   = time.time()
        query = f"{alert['item']} {alert['date']} {alert['classification']}"
        docs  = self._retrieve(query)
        ctx   = self._context_str(docs)

        if self.llm:
            from src.phase3.prompt_library import ROOT_CAUSE_PROMPT
            prompt = ROOT_CAUSE_PROMPT.format(
                context=ctx, **alert,
                prophet_class=alert.get("prophet_class","N/A"),
                xgboost_class=alert.get("xgboost_class","N/A"),
            )
            try:
                return self.llm(prompt)
            except Exception:
                pass
        # Fallback
        return (
            f"Based on similar events, this {alert['classification']} anomaly for "
            f"{alert['item']} on {alert['date']} (variance: {alert['variance_pct']:+.1f}%) "
            f"may be driven by demand pattern shifts or calendar effects. "
            f"Prophet classified as '{alert.get('prophet_class','N/A')}', "
            f"XGBoost as '{alert.get('xgboost_class','N/A')}'."
        )

    def recommend(self, alert: dict) -> str:
        t0   = time.time()
        query = f"ordering recommendation {alert['classification']} {alert['item']}"
        docs  = self._retrieve(query)
        ctx   = self._context_str(docs)

        if self.llm:
            from src.phase3.prompt_library import ACTION_RECOMMENDATION_PROMPT
            prompt = ACTION_RECOMMENDATION_PROMPT.format(
                context=ctx,
                item=alert["item"],
                date=alert["date"],
                classification=alert["classification"],
                variance_pct=alert.get("variance_pct", 0),
                sales_impact=alert.get("sales_impact", 0),
                forecast=alert.get("forecast_units", 0),
                is_holiday=alert.get("is_holiday", False),
            )
            try:
                return self.llm(prompt)
            except Exception:
                pass
        # Fallback to playbook
        from src.phase3.prompt_library import get_playbook_response
        return get_playbook_response(
            alert["classification"],
            alert.get("variance_pct", 0),
            alert.get("sales_impact", 0),
        )

    @staticmethod
    def _rule_based_answer(question: str, context: str) -> str:
        q = question.lower()
        if "under" in q:
            return ("Based on current data, under-ordered items show demand exceeding "
                    "forecast. Review items classified 'under' and increase next order "
                    "by 20-30%. Check for upcoming events or promotions.\n\n"
                    f"Context:\n{context[:500]}")
        if "over" in q:
            return ("Over-ordered items have forecast exceeding actual demand. "
                    "Consider reducing orders by 15-25%. Confirm no promotions "
                    "are planned before reducing.\n\n"
                    f"Context:\n{context[:500]}")
        if "holiday" in q:
            return ("Holiday periods show elevated demand variability. "
                    "Items flagged as is_holiday=1 often exceed forecast bounds. "
                    "Consider adding a 15% buffer for upcoming holidays.\n\n"
                    f"Context:\n{context[:500]}")
        return (f"Here is what I found in the store data:\n\n{context[:600]}\n\n"
                "Please review the Alert Explorer tab for detailed anomaly breakdowns.")
