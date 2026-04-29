"""
phase3/prompt_library.py – All prompt templates and playbook rules
for the GenAI Forecast Anomaly Assistant.
"""

# ── Prompt Templates ──────────────────────────────────────────────────────────

ANOMALY_SUMMARY_PROMPT = """You are a retail forecasting assistant for Sam's Club store managers.

Given the following anomaly data for {item} on {date} at store {store}:
- Actual units sold: {actual}
- AI-adjusted forecast: {forecast}
- Variance: {variance} units ({variance_pct:+.1f}%)
- Classification: {classification}
- Sales impact: ${sales_impact:,.2f}
- Holiday: {is_holiday}
- Selected model: {selected_model}

Write a 2-3 sentence plain-English summary of this anomaly for a store manager.
Be concise and actionable. Do not use jargon.
"""

ROOT_CAUSE_PROMPT = """You are a retail forecasting expert at Sam's Club.

Anomaly context:
{context}

Current alert:
- Item: {item}
- Date: {date}
- Store: {store}
- Actual sold: {actual} units
- Forecast was: {forecast} units
- Classification: {classification}
- Prophet model says: {prophet_class}
- XGBoost model says: {xgboost_class}
- Holiday: {is_holiday}

Based on similar past events and the current data, explain in 3-4 sentences
what likely caused this anomaly. Focus on actionable root causes.
"""

ACTION_RECOMMENDATION_PROMPT = """You are a Sam's Club inventory planning advisor.

Alert details:
- Item: {item}
- Date: {date}
- Classification: {classification} ({variance_pct:+.1f}% variance)
- Sales impact: ${sales_impact:,.2f}
- Selected model recommendation: {forecast} units
- Holiday factor: {is_holiday}

Similar past actions:
{context}

Provide 3 numbered, specific ordering recommendations for the store manager.
Keep each recommendation to 1-2 sentences. Be direct and practical.
"""

CONVERSATIONAL_PROMPT = """You are an AI assistant for Sam's Club store forecasting and inventory management.

Store data context (recent anomalies and trends):
{context}

Conversation history:
{history}

Store manager's question: {question}

Answer helpfully and specifically using the context provided.
If you don't have enough data to answer confidently, say so.
Keep your answer under 150 words unless detail is specifically requested.
"""

# ── Playbook Rules (no LLM needed) ───────────────────────────────────────────

PLAYBOOK = {
    "under": {
        "action":    "Increase next order by 20–30%",
        "priority":  "High",
        "note":      "Check if holiday or event is driving demand spike.",
    },
    "over": {
        "action":    "Reduce next order by 15–25%",
        "priority":  "Medium",
        "note":      "Verify no upcoming promotions before reducing.",
    },
    "insufficient": {
        "action":    "Manual review — model confidence is low",
        "priority":  "High",
        "note":      "Cross-check with Prophet and XGBoost outputs.",
    },
    "good": {
        "action":    "No action required",
        "priority":  "Low",
        "note":      "Continue monitoring.",
    },
}

def get_playbook_response(classification: str, variance_pct: float, sales_impact: float) -> str:
    """Return a rule-based recommendation string without needing an LLM."""
    rule = PLAYBOOK.get(classification, PLAYBOOK["good"])
    urgency = "URGENT — " if abs(sales_impact) > 500 or abs(variance_pct) > 40 else ""
    return (
        f"{urgency}{rule['action']}.\n"
        f"Priority: {rule['priority']}.\n"
        f"Note: {rule['note']}"
    )
