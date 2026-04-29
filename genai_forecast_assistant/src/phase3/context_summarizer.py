"""
phase3/context_summarizer.py – Converts DataFrame rows into text chunks
for embedding and retrieval in the RAG pipeline.
"""
import pandas as pd
from typing import Optional

def row_to_text(row: pd.Series) -> str:
    """Convert a single DataFrame row to a human-readable text chunk."""
    holiday_str = "Yes" if row.get("is_holiday", 0) else "No"
    weekend_str = "Yes" if row.get("is_weekend", 0) else "No"
    closed_str  = "Yes" if row.get("ClubsClosed", 0) else "No"

    # Build explanation snippet from AI explanation summary if available
    expl = str(row.get("explanations_summary_ai_safe", "")) or ""
    expl_snippet = expl[:300] if expl and expl != "nan" else "No AI explanation available."

    text = (
        f"Date: {row.get('date_str', row.get('wanted_date', 'unknown'))} | "
        f"Item: {row.get('item_desc', 'unknown')} | "
        f"Store: {row.get('store_nbr', 'unknown')} | "
        f"Actual sold: {row.get('sum_scan_cnt', 0)} units | "
        f"Sales: ${row.get('sales', 0):.2f} | "
        f"Original forecast: {row.get('fcst_unstandardized', 0):.0f} units | "
        f"AI forecast: {row.get('new_forecast', 0):.0f} units | "
        f"Variance: {row.get('variance_units', 0):+.0f} units "
        f"({row.get('variance_pct', 0):+.1f}%) | "
        f"Classification: {row.get('consensus_class', 'unknown')} | "
        f"Selected model: {row.get('selected_model', 'unknown')} | "
        f"Prophet: {row.get('prophet_class', 'N/A')} | "
        f"XGBoost: {row.get('xgboost_class', 'N/A')} | "
        f"Sales impact: ${row.get('original_fcst_sales_lost', 0):.2f} | "
        f"Within bounds: {'Yes' if row.get('within_bounds', 1) else 'No'} | "
        f"Holiday: {holiday_str} | Weekend: {weekend_str} | "
        f"Clubs closed: {closed_str} | "
        f"Explanation: {expl_snippet}"
    )
    return text


def df_to_texts(df: pd.DataFrame, anomaly_only: bool = False) -> list[str]:
    """Convert a DataFrame to a list of text chunks for embedding."""
    if anomaly_only:
        df = df[df["within_bounds"] == 0]
    texts = []
    for _, row in df.iterrows():
        texts.append(row_to_text(row))
    return texts


def summarise_context(retrieved_docs: list) -> str:
    """Combine retrieved RAG documents into a single context string."""
    if not retrieved_docs:
        return "No similar historical events found."
    snippets = []
    for i, doc in enumerate(retrieved_docs[:5], 1):
        content = getattr(doc, "page_content", str(doc))
        snippets.append(f"[{i}] {content[:400]}")
    return "\n\n".join(snippets)
