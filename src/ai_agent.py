"""
AI agent: builds a structured prompt from the metrics bundle and calls
OpenAI GPT-4o to generate natural-language recommendations.

The model is grounded in computed metrics (never raw CSV rows) to
minimise hallucination risk.
"""

from __future__ import annotations

import json
import time
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _df_to_records(df: Optional[pd.DataFrame], max_rows: int = 10) -> list[dict]:
    """Convert a DataFrame to a trimmed list of dicts for the prompt."""
    if df is None or df.empty:
        return []
    return df.head(max_rows).round(2).to_dict(orient="records")


def _top_actions_records(metrics: dict, max_rows: int = 10) -> list[dict]:
    """
    Return the top priority actions as a trimmed list of dicts for the prompt.
    Items with priority_score < 0.35 (low priority) are excluded so the model
    focuses on high-impact actions only.
    """
    ta_df = metrics.get("top_actions")
    if ta_df is None or ta_df.empty:
        # Fall back to restock_alerts if top_actions not computed yet
        ta_df = metrics.get("restock_alerts")
    if ta_df is None or ta_df.empty:
        return []

    keep_cols = [c for c in [
        "item_name", "priority_score",
        "action_type", "urgency_level", "confidence_level",
        "daily_velocity", "total_sales",
        "impact_label", "impact_value",
        "recommended_action",
    ] if c in ta_df.columns]

    filtered = ta_df[keep_cols].copy()
    if "priority_score" in filtered.columns:
        # Exclude low-priority items (score < 0.35)
        filtered = filtered[filtered["priority_score"] >= 0.35]

    return filtered.head(max_rows).round(2).to_dict(orient="records")


def build_prompt(metrics: dict, store_name: str = "the store") -> str:
    """
    Construct the system + user prompt string from the metrics bundle.
    """
    kpis = metrics.get("kpis", {})
    top = _df_to_records(metrics.get("top_performers"))
    slow = _df_to_records(metrics.get("slow_movers"))
    margins = _df_to_records(metrics.get("margin_analysis"))
    cats = _df_to_records(metrics.get("category_breakdown"))
    wow = _df_to_records(metrics.get("week_over_week"))

    # Priority actions (top items only; low-priority filtered out)
    top_actions = _top_actions_records(metrics, max_rows=10)

    # Confidence: include item_name, score, level, action_type, signals for top 10 items
    conf_df = metrics.get("inventory_confidence")
    conf_summary: list[dict] = []
    if conf_df is not None and not conf_df.empty:
        keep_cols = [c for c in [
            "item_name", "confidence_score", "confidence_level",
            "action_type", "signals_triggered",
        ] if c in conf_df.columns]
        conf_summary = _df_to_records(conf_df[keep_cols], max_rows=10)

    data_block = {
        "store": store_name,
        "period": f"{kpis.get('date_from')} to {kpis.get('date_to')} ({kpis.get('days_in_period')} days)",
        "kpis": {
            "total_revenue_usd": round(kpis.get("total_revenue", 0), 2),
            "total_units_sold": kpis.get("total_units", 0),
            "unique_items": kpis.get("unique_items", 0),
            "avg_gross_margin_pct": (
                round(kpis.get("avg_margin_pct"), 1)
                if kpis.get("avg_margin_pct") is not None
                else "N/A"
            ),
            "top_category": kpis.get("top_category", "N/A"),
        },
        # Priority Engine — highest-impact items only (sorted by priority_score desc,
        # low-priority items excluded). Use these as the primary source for
        # restock recommendations; do NOT manufacture items not listed here.
        "top_priority_actions": top_actions,
        "top_10_performers_by_revenue": top,
        "slow_movers": slow,
        "margin_concerns": [r for r in margins if r.get("margin_flag") in ("Negative", "Low (<10%)", "Watch")],
        "category_breakdown": cats,
        "week_over_week": wow,
        "inventory_confidence_by_item": conf_summary,
    }

    data_json = json.dumps(data_block, default=str, indent=2)

    prompt = f"""You are an expert retail sales analyst for a beverage/liquor store.

Below is a JSON summary of the sales data for {store_name}. Use ONLY the numbers
provided — do not invent or estimate figures not present in the data.

{data_json}

--- FIELD DEFINITIONS ---

top_priority_actions  (PRIMARY source — use these first for all restock recommendations):
  priority_score    — composite score [0–1] combining urgency_level (35 %), revenue (30 %),
                      action_type (20 %), confidence_level (15 %). Items below 0.35 excluded.
                      Do NOT reference items absent from this list.
  urgency_level     — High / Medium / Low  (velocity + revenue contribution combined)
  action_type       — REORDER / VERIFY + POSSIBLE ACTION / VERIFY ONLY
  total_sales       — revenue contribution for the period
  daily_velocity    — average units sold per day
  impact_label      — primary financial impact category:
                        "Revenue at Risk"     → estimated revenue lost from a potential stockout
                        "Revenue Opportunity" → potential revenue if stock is confirmed low and reordered
                        "Money Lost"          → item is currently being sold below cost
                        "Operational Risk"    → low-confidence data; monetary estimate unreliable
  impact_value      — the monetary estimate in USD (null for Operational Risk)
                      Formula:
                        Revenue at Risk / Opportunity = daily_velocity × 14 days × avg_unit_price
                        Money Lost                    = (avg_unit_cost − avg_unit_price) × units_sold

inventory_confidence_by_item:
  confidence_score  — data-quality score 0–100
  confidence_level  — High (70–100) / Medium (40–69) / Low (0–39)
  action_type       — derived from confidence
  signals_triggered — which data-quality issues were detected

Important signal definitions:
  - "Negative Inventory": on-hand stock went below zero — data integrity problem.
    Does NOT mean sales transactions are wrong.
  - "Returns/Corrections": negative units_sold rows (refunds, voids) — normal business
    event. NOT evidence of inventory inaccuracy. Treat as Medium confidence if the
    only issue present.

--- OUTPUT FORMAT ---

Every recommendation MUST include all five fields, clearly labelled:
  • Confidence: <High / Medium / Low>
  • Action Type: <REORDER / VERIFY + POSSIBLE ACTION / VERIFY ONLY>
  • Urgency: <High / Medium / Low>
  • Impact: <impact_label> — $<impact_value> (or "data quality issue" for Operational Risk)
  • Reason: one sentence grounded in the data (velocity, revenue, signals)

Lead every section with the highest-impact items first (sort by impact_value desc, then priority_score).
Do NOT include items with urgency_level = Low in restock recommendations.
Do NOT invent impact values — use only what is in impact_value.

Based on this data, provide a structured analysis with the following sections:

## Executive Summary
Write 3-4 sentences summarising overall performance, revenue, and standout trends.
Mention the top 1-2 priority items and their financial impact by name.

## Top 3 Restock Recommendations
Draw ONLY from top_priority_actions. List the top 3 sorted by impact_value desc. For each:
- Item name, priority score, velocity, and total_sales
- Five-field format: Confidence / Action Type / Urgency / Impact / Reason
- Concrete next step calibrated to action_type:
    REORDER                  → state urgency; reference the Revenue at Risk figure
    VERIFY + POSSIBLE ACTION → what to verify; state Revenue Opportunity if confirmed
    VERIFY ONLY              → what audit to run; note Operational Risk; NO order quantity
- For "Money Lost" items: flag that the pricing issue must be resolved before reordering

## Top 3 Slow Mover Actions
Suggest concrete actions (discount, bundle, discontinue) for the 3 slowest items.
Five-field format for each item. Include any cash-locked or margin implications.

## Margin Concerns
Highlight items/categories with low or negative margins.
If any top_priority_actions item has impact_label = "Money Lost", call it out here too.
Suggest pricing or cost actions.

## Inventory Data Confidence
Summarise data quality. Clearly separate Negative Inventory (intake problem) from
Returns/Corrections (normal refunds). Flag any Operational Risk items from top_priority_actions.

## Strategic Recommendations
2-3 broader suggestions from category breakdown and week-over-week trends.
Include Urgency, Impact, and Reason for each.

Keep each section concise and actionable. Use bullet points. Do not repeat raw numbers excessively."""

    return prompt


# ---------------------------------------------------------------------------
# OpenAI call
# ---------------------------------------------------------------------------

def run_agent(
    metrics: dict,
    api_key: str,
    store_name: str = "the store",
    model: str = "gpt-4o",
    max_retries: int = 3,
) -> dict:
    """
    Call GPT-4o with the metrics prompt and return structured response sections.

    Returns:
        {
            "raw_response": str,
            "sections": {
                "executive_summary": str,
                "restock_recommendations": str,
                "slow_mover_actions": str,
                "margin_concerns": str,
                "strategic_recommendations": str,
            },
            "error": str | None
        }
    """
    try:
        from openai import OpenAI
    except ImportError:
        return {
            "raw_response": "",
            "sections": {},
            "error": "openai package not installed. Run: pip install openai",
        }

    client = OpenAI(api_key=api_key)
    prompt = build_prompt(metrics, store_name)

    last_error: Optional[str] = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert retail sales analyst. "
                            "Provide clear, concise, actionable insights grounded in the data provided."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=1800,
            )
            raw = response.choices[0].message.content or ""
            return {
                "raw_response": raw,
                "sections": _parse_sections(raw),
                "error": None,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # exponential back-off: 1s, 2s, 4s

    return {
        "raw_response": "",
        "sections": {},
        "error": f"OpenAI call failed after {max_retries} attempts: {last_error}",
    }


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

def _parse_sections(raw: str) -> dict[str, str]:
    """
    Split the raw markdown response into named sections.
    Falls back gracefully if headers are missing.
    """
    section_keys = {
        "executive_summary": ["## Executive Summary", "Executive Summary"],
        "restock_recommendations": ["## Top 3 Restock Recommendations", "Restock Recommendations"],
        "slow_mover_actions": ["## Top 3 Slow Mover Actions", "Slow Mover Actions"],
        "margin_concerns": ["## Margin Concerns", "Margin Concerns"],
        "inventory_confidence_notes": ["## Inventory Data Confidence", "Inventory Data Confidence"],
        "strategic_recommendations": ["## Strategic Recommendations", "Strategic Recommendations"],
    }

    sections: dict[str, str] = {}

    # Find the positions of each section header in the raw text
    positions: list[tuple[int, str, str]] = []
    for key, headers in section_keys.items():
        for header in headers:
            idx = raw.find(header)
            if idx != -1:
                positions.append((idx, key, header))
                break

    positions.sort(key=lambda x: x[0])

    for i, (start_idx, key, header) in enumerate(positions):
        content_start = start_idx + len(header)
        content_end = positions[i + 1][0] if i + 1 < len(positions) else len(raw)
        sections[key] = raw[content_start:content_end].strip()

    # If parsing failed, put everything in executive_summary
    if not sections:
        sections["executive_summary"] = raw.strip()

    return sections
