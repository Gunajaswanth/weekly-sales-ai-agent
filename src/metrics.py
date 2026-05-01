"""
Business logic: compute all decision metrics from the cleaned DataFrame.

All functions accept a cleaned canonical DataFrame and return structured data
(DataFrames or dicts) that feed both the Streamlit UI and the AI prompt.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import numpy as np

from src.confidence import compute_item_confidence


# ---------------------------------------------------------------------------
# KPI Summary
# ---------------------------------------------------------------------------

def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Top-level KPI summary for the period.

    Returns dict with keys:
        total_revenue, total_units, unique_items, unique_categories,
        avg_margin_pct, date_range, days_in_period, top_category
    """
    kpis: dict = {}

    kpis["total_revenue"] = float(df["total_sales"].sum()) if "total_sales" in df.columns else 0.0
    kpis["total_units"] = int(df["units_sold"].sum()) if "units_sold" in df.columns else 0
    kpis["unique_items"] = int(df["item_name"].nunique()) if "item_name" in df.columns else 0
    kpis["unique_categories"] = int(df["category"].nunique()) if "category" in df.columns else 0

    if "gross_margin_pct" in df.columns:
        kpis["avg_margin_pct"] = float(df["gross_margin_pct"].mean())
    else:
        kpis["avg_margin_pct"] = None

    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        kpis["date_from"] = str(df["date"].min().date())
        kpis["date_to"] = str(df["date"].max().date())
        delta = (df["date"].max() - df["date"].min()).days + 1
        kpis["days_in_period"] = int(delta)
    else:
        kpis["date_from"] = "N/A"
        kpis["date_to"] = "N/A"
        kpis["days_in_period"] = 7  # default assumption

    if "category" in df.columns and "total_sales" in df.columns:
        kpis["top_category"] = (
            df.groupby("category")["total_sales"].sum().idxmax()
        )
    else:
        kpis["top_category"] = "N/A"

    return kpis


# ---------------------------------------------------------------------------
# Top Performers
# ---------------------------------------------------------------------------

def top_performers(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Top N items by total revenue for the period.

    Returns a DataFrame with columns:
        item_name, category, vendor, units_sold, total_sales, avg_price, avg_margin_pct
    """
    agg: dict = {
        "units_sold": "sum",
        "total_sales": "sum",
    }
    group_cols = ["item_name"]
    if "category" in df.columns:
        group_cols.append("category")
    if "vendor" in df.columns:
        group_cols.append("vendor")
    if "unit_price" in df.columns:
        agg["unit_price"] = "mean"
    if "gross_margin_pct" in df.columns:
        agg["gross_margin_pct"] = "mean"

    result = (
        df.groupby(group_cols, as_index=False)
        .agg(agg)
        .rename(columns={"unit_price": "avg_price", "gross_margin_pct": "avg_margin_pct"})
        .sort_values("total_sales", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
    return result


# ---------------------------------------------------------------------------
# Slow Movers
# ---------------------------------------------------------------------------

def slow_movers(df: pd.DataFrame, percentile: float = 15.0) -> pd.DataFrame:
    """
    Items in the bottom `percentile`% by units_sold within their category.

    Returns DataFrame sorted by units_sold ascending.
    """
    item_totals = (
        df.groupby(["item_name", "category"] if "category" in df.columns else ["item_name"],
                   as_index=False)
        .agg(
            units_sold=("units_sold", "sum"),
            total_sales=("total_sales", "sum") if "total_sales" in df.columns else ("units_sold", "count"),
        )
    )

    if "category" in item_totals.columns:
        threshold_map = (
            item_totals.groupby("category")["units_sold"]
            .quantile(percentile / 100)
            .to_dict()
        )
        item_totals["threshold"] = item_totals["category"].map(threshold_map)
    else:
        threshold = item_totals["units_sold"].quantile(percentile / 100)
        item_totals["threshold"] = threshold

    slow = item_totals[item_totals["units_sold"] <= item_totals["threshold"]].copy()
    slow = slow.drop(columns=["threshold"]).sort_values("units_sold").reset_index(drop=True)
    return slow


# ---------------------------------------------------------------------------
# Restock Alerts
# ---------------------------------------------------------------------------

def restock_alerts(
    df: pd.DataFrame,
    percentile: float = 85.0,
    confidence_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Items in the top `percentile`% by daily sales velocity (units_sold / days).

    High velocity = likely to need restocking soon.
    If confidence_df is provided, joins inventory confidence columns (including
    action_type) and computes urgency_level + a specific recommended_action that
    combines velocity, revenue contribution, and confidence level.

    New columns added (do not replace existing metrics):
      urgency_level — High / Medium / Low  (velocity × revenue combined score)
      action_type   — REORDER / VERIFY + POSSIBLE ACTION / VERIFY ONLY

    Returns DataFrame sorted by daily_velocity descending.
    """
    days = 7  # default
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        delta = (df["date"].max() - df["date"].min()).days
        days = max(delta, 1)

    group_cols = ["item_name"]
    if "category" in df.columns:
        group_cols.append("category")
    if "vendor" in df.columns:
        group_cols.append("vendor")

    agg_kwargs: dict = {"units_sold": ("units_sold", "sum")}
    if "total_sales" in df.columns:
        agg_kwargs["total_sales"] = ("total_sales", "sum")

    item_totals = (
        df.groupby(group_cols, as_index=False)
        .agg(**agg_kwargs)
    )
    item_totals["daily_velocity"] = item_totals["units_sold"] / days

    threshold = item_totals["daily_velocity"].quantile(percentile / 100)
    alerts = item_totals[item_totals["daily_velocity"] >= threshold].copy()
    alerts = alerts.sort_values("daily_velocity", ascending=False).reset_index(drop=True)

    # ---- Existing urgency (Critical / High / Medium) — unchanged -----------
    alerts["urgency"] = pd.cut(
        alerts["daily_velocity"],
        bins=[-np.inf, threshold * 1.5, threshold * 2.5, np.inf],
        labels=["Medium", "High", "Critical"],
    )

    # ---- New: urgency_level (High / Medium / Low) --------------------------
    # Combines normalised daily_velocity (60 %) + normalised total_sales (40 %)
    # to identify top-selling, high-revenue items that need attention first.
    n = len(alerts)
    if n == 0:
        pass
    elif n == 1:
        alerts["urgency_level"] = "High"
    else:
        vel_max = alerts["daily_velocity"].max() or 1.0
        vel_norm = alerts["daily_velocity"] / vel_max

        if "total_sales" in alerts.columns:
            rev_max = alerts["total_sales"].max() or 1.0
            rev_norm = alerts["total_sales"] / rev_max
        else:
            rev_norm = vel_norm

        combined = 0.6 * vel_norm + 0.4 * rev_norm

        p33 = float(combined.quantile(1 / 3))
        p66 = float(combined.quantile(2 / 3))

        def _urgency_level(score: float) -> str:
            if score >= p66:
                return "High"
            if score >= p33:
                return "Medium"
            return "Low"

        alerts["urgency_level"] = combined.apply(_urgency_level)

    # ---- Join inventory confidence ----------------------------------------
    if confidence_df is not None and not confidence_df.empty:
        conf_cols = [
            "item_name", "confidence_score", "confidence_level",
            "action_type", "recommended_action",
        ]
        available = [c for c in conf_cols if c in confidence_df.columns]
        alerts = alerts.merge(
            confidence_df[available],
            on="item_name",
            how="left",
        )

        # Per-item recommended_action combining velocity, revenue, and confidence
        def _action(row: pd.Series) -> str:
            level = str(row.get("confidence_level") or "High")
            ul = str(row.get("urgency_level") or "Medium")
            vel = float(row.get("daily_velocity") or 0)
            vel_str = f"{vel:.1f} units/day"

            if level == "Low":
                return (
                    f"VERIFY ONLY — conduct physical count before any order; "
                    f"inventory data has reliability issues ({vel_str} velocity)."
                )
            if level == "Medium":
                if ul == "High":
                    return (
                        f"VERIFY + REORDER — top-selling item: verify current stock urgently, "
                        f"then reorder ({vel_str} velocity, high revenue contribution)."
                    )
                if ul == "Medium":
                    return (
                        f"VERIFY + POSSIBLE ACTION — moderate priority: confirm stock level "
                        f"and reorder if confirmed low ({vel_str} velocity)."
                    )
                return (
                    f"VERIFY + POSSIBLE ACTION — check current stock before ordering "
                    f"({vel_str} velocity)."
                )
            # High confidence
            if ul == "High":
                return (
                    f"REORDER IMMEDIATELY — top-selling, high-revenue item with reliable data; "
                    f"act now ({vel_str} velocity)."
                )
            if ul == "Medium":
                return (
                    f"REORDER SOON — solid velocity and revenue, data reliable; "
                    f"schedule restock ({vel_str} velocity)."
                )
            return (
                f"REORDER — fast-moving item; replenish as part of normal cycle "
                f"({vel_str} velocity)."
            )

        alerts["recommended_action"] = alerts.apply(_action, axis=1)

    else:
        # Fallback: no confidence data
        alerts["confidence_level"] = "High"
        alerts["confidence_score"] = 100
        alerts["action_type"] = "REORDER"

        def _action_no_conf(row: pd.Series) -> str:
            ul = str(row.get("urgency_level") or "Medium")
            vel = float(row.get("daily_velocity") or 0)
            vel_str = f"{vel:.1f} units/day"
            if ul == "High":
                return (
                    f"REORDER IMMEDIATELY — top-selling, high-revenue item "
                    f"({vel_str} velocity)."
                )
            if ul == "Medium":
                return f"REORDER SOON — elevated velocity ({vel_str})."
            return f"REORDER — monitor and replenish ({vel_str} velocity)."

        alerts["recommended_action"] = alerts.apply(_action_no_conf, axis=1)

    return alerts


# ---------------------------------------------------------------------------
# Impact Engine
# ---------------------------------------------------------------------------

#: Default forward-looking window for Revenue / Profit at Risk estimates.
#: Represents how many days the item could be out of stock before replenishment.
#: Configurable via compute_impact(days_horizon=...) or compute_all(days_horizon=...).
DEFAULT_STOCKOUT_HORIZON: int = 7


def _build_item_stats(df: pd.DataFrame) -> dict[str, dict]:
    """
    Aggregate per-item unit economics from the cleaned DataFrame.
    Returns {item_name: {unit_price, unit_cost, gross_margin_pct, units_sold}}.
    """
    agg: dict = {"units_sold": ("units_sold", "sum")}
    if "unit_price" in df.columns:
        agg["unit_price"] = ("unit_price", "mean")
    if "unit_cost" in df.columns:
        agg["unit_cost"] = ("unit_cost", "mean")
    if "gross_margin_pct" in df.columns:
        agg["gross_margin_pct"] = ("gross_margin_pct", "mean")
    if "total_sales" in df.columns:
        agg["total_sales"] = ("total_sales", "sum")

    stats = df.groupby("item_name", as_index=False).agg(**agg)
    return stats.set_index("item_name").to_dict(orient="index")


def _impact_conf_from_data(inv_confidence: str, has_cost: bool, has_price: bool) -> str:
    """
    Determines how reliable the monetary impact estimate is, independent of
    the inventory confidence score (which measures data quality of stock counts).

    High:   High inventory confidence + cost data available → profit-based, most accurate
    Medium: High confidence but no cost data (revenue estimate), OR
            Medium confidence + cost available
    Low:    Low inventory confidence, no price data, or non-monetary categories
    """
    if not has_price:
        return "Low"
    if inv_confidence == "Low":
        return "Low"
    if inv_confidence == "High" and has_cost:
        return "High"
    return "Medium"


#: Multipliers applied to impact_value to produce effective_impact.
#: Discounts the monetary estimate by how reliable it is.
_IMPACT_CONF_MULT: dict[str, float] = {"High": 1.0, "Medium": 0.7, "Low": 0.3}


def compute_impact(
    alerts_df: pd.DataFrame,
    source_df: pd.DataFrame,
    days_horizon: int = DEFAULT_STOCKOUT_HORIZON,
) -> pd.DataFrame:
    """
    Append four new columns to a priority-scored alerts DataFrame:

      impact_label      — category of financial impact (see below)
      impact_value      — monetary estimate in USD (None when not reliable)
      impact_confidence — High / Medium / Low: reliability of the dollar estimate
      impact_basis      — one-line description of the formula and data used

    Impact categories (checked in strict priority order):

      "Money Lost"               — avg_unit_cost > avg_unit_price: selling at a loss.
                                   value = (cost − price) × units_sold
                                   colour: red

      "Operational Risk"         — Low inventory confidence or VERIFY ONLY action.
                                   value = None (physical count required first).
                                   colour: amber

      "Potential Revenue at Risk"— VERIFY + POSSIBLE ACTION, velocity ≥ median.
                                   Fast-moving item with uncertain stock data.
                                   value = capped_velocity × days_horizon × unit
                                   (profit-based if cost available, else revenue).
                                   colour: amber/orange

      "Data Quality Issue"       — VERIFY + POSSIBLE ACTION, velocity < median.
                                   Slow item with uncertain data — not worth estimating.
                                   value = None
                                   colour: amber

      "Profit at Risk"           — REORDER, cost data available.
                                   value = capped_velocity × days_horizon × (price − cost)
                                   colour: red

      "Revenue at Risk"          — REORDER, no cost data.
                                   value = capped_velocity × days_horizon × price
                                   colour: red

    Improvements over v1:
      • days_horizon is configurable (default {DEFAULT_STOCKOUT_HORIZON}, was hardcoded 14)
      • Profit-based estimate when cost data is present (more conservative / realistic)
      • VERIFY path split on velocity vs median: risk framing vs data quality framing
      • impact_confidence column: High / Medium / Low reflecting data availability
      • daily_velocity capped at 95th percentile before computation (resists outliers)

    Returns a copy of alerts_df with the four new columns.  Does not mutate inputs.
    """
    if alerts_df.empty or source_df.empty:
        result = alerts_df.copy()
        for col in ("impact_label", "impact_value", "impact_confidence", "impact_basis"):
            result[col] = pd.NA
        return result

    item_stats = _build_item_stats(source_df)
    result = alerts_df.copy()

    # ---- 95th-percentile velocity cap (resists bulk-order outliers) ----------
    if "daily_velocity" in result.columns and len(result) > 1:
        vel_cap = float(result["daily_velocity"].quantile(0.95))
    elif "daily_velocity" in result.columns:
        vel_cap = float(result["daily_velocity"].max())
    else:
        vel_cap = 1.0
    vel_cap = max(vel_cap, 0.001)  # prevent division-by-zero edge case

    # ---- Median velocity for the VERIFY split --------------------------------
    if "daily_velocity" in result.columns and len(result) > 0:
        median_vel = float(result["daily_velocity"].median())
    else:
        median_vel = 0.0

    def _get_impact(row: pd.Series) -> dict:
        item   = str(row.get("item_name") or "")
        stats  = item_stats.get(item, {})

        avg_price_raw = stats.get("unit_price")
        avg_cost_raw  = stats.get("unit_cost")

        avg_price = (
            float(avg_price_raw)
            if avg_price_raw is not None and not pd.isna(avg_price_raw)
            else 0.0
        )
        avg_cost = (
            float(avg_cost_raw)
            if avg_cost_raw is not None and not pd.isna(avg_cost_raw)
            else None
        )

        has_price = avg_price > 0
        has_cost  = avg_cost is not None

        units      = float(row.get("units_sold")     or 0)
        raw_vel    = float(row.get("daily_velocity") or 0)
        vel_capped = min(raw_vel, vel_cap)          # outlier-capped
        confidence = str(row.get("confidence_level") or "High")
        action     = str(row.get("action_type")      or "REORDER")

        # -- Forward-looking unit value: profit if cost available, else revenue -
        if has_cost and has_price and avg_cost < avg_price:
            unit_value    = avg_price - avg_cost
            basis_tag     = f"profit/unit × {days_horizon}d (cost data available)"
            is_profit     = True
        elif has_price:
            unit_value    = avg_price
            basis_tag     = f"revenue/unit × {days_horizon}d (no cost data — margin unknown)"
            is_profit     = False
        else:
            unit_value    = 0.0
            basis_tag     = "no unit price data"
            is_profit     = False

        forward_value = vel_capped * days_horizon * unit_value

        # ---- Priority 1: selling at a loss ----------------------------------
        if has_cost and has_price and avg_cost > avg_price:
            loss     = (avg_cost - avg_price) * units
            imp_conf = "High" if confidence == "High" else "Medium"
            return {
                "impact_label":      "Money Lost",
                "impact_value":      round(loss, 2),
                "impact_confidence": imp_conf,
                "impact_basis":      f"(cost − price) × units sold — actively selling below cost",
            }

        # ---- Priority 2: low confidence / verify-only → no estimate --------
        if confidence == "Low" or action == "VERIFY ONLY":
            return {
                "impact_label":      "Operational Risk",
                "impact_value":      None,
                "impact_confidence": "Low",
                "impact_basis":      "Inventory data quality too low — physical count required first",
            }

        # ---- Priority 3: VERIFY + POSSIBLE ACTION ---------------------------
        if "VERIFY" in action:
            if raw_vel >= median_vel:
                # Fast-moving item with uncertain data → risk framing
                val      = round(forward_value, 2) if forward_value > 0 else None
                imp_conf = _impact_conf_from_data(confidence, has_cost, has_price)
                return {
                    "impact_label":      "Potential Revenue at Risk",
                    "impact_value":      val,
                    "impact_confidence": imp_conf,
                    "impact_basis":      f"Unverified stock — potential: {basis_tag}",
                }
            else:
                # Slow VERIFY item → flag quality concern, no monetary estimate
                return {
                    "impact_label":      "Data Quality Issue",
                    "impact_value":      None,
                    "impact_confidence": "Low",
                    "impact_basis":      "Low velocity + unverified stock — estimate not reliable",
                }

        # ---- Priority 4: REORDER (high confidence) --------------------------
        label    = "Profit at Risk" if is_profit else "Revenue at Risk"
        val      = round(forward_value, 2) if forward_value > 0 else None
        imp_conf = _impact_conf_from_data(confidence, has_cost, has_price)
        return {
            "impact_label":      label,
            "impact_value":      val,
            "impact_confidence": imp_conf,
            "impact_basis":      basis_tag,
        }

    impact_rows = result.apply(_get_impact, axis=1)
    result["impact_label"]      = impact_rows.map(lambda x: x["impact_label"])
    result["impact_value"]      = impact_rows.map(lambda x: x["impact_value"])
    result["impact_confidence"] = impact_rows.map(lambda x: x["impact_confidence"])
    result["impact_basis"]      = impact_rows.map(lambda x: x["impact_basis"])

    # effective_impact = impact_value × confidence multiplier
    # Provides a risk-adjusted monetary figure used for ranking and summaries.
    def _eff_impact(row: pd.Series):
        val  = row.get("impact_value")
        conf = str(row.get("impact_confidence") or "Low")
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        try:
            return round(float(val) * _IMPACT_CONF_MULT.get(conf, 0.3), 2)
        except (TypeError, ValueError):
            return None

    result["effective_impact"] = result.apply(_eff_impact, axis=1)

    return result


def compute_impact_summary(impact_df: pd.DataFrame) -> dict:
    """
    Aggregate store-level impact totals across ALL restock alert items
    (not just the top 10). Returns a dict suitable for KPI display.

    Keys:
      total_money_lost          — sum of impact_value where label == "Money Lost"
      total_at_risk             — sum of impact_value for all "at risk" labels
      n_operational_risk        — count of Operational Risk items
      n_data_quality            — count of Data Quality Issue items
      n_high_impact_confidence  — count of High-confidence estimates
      days_horizon              — the horizon used (for display)
    """
    empty: dict = {
        "total_money_lost": 0.0,
        "total_at_risk": 0.0,
        "n_operational_risk": 0,
        "n_data_quality": 0,
        "n_high_impact_confidence": 0,
        "days_horizon": DEFAULT_STOCKOUT_HORIZON,
    }
    if impact_df.empty or "impact_label" not in impact_df.columns:
        return empty

    iv = pd.to_numeric(impact_df.get("impact_value", pd.Series(dtype=float)), errors="coerce").fillna(0)
    il = impact_df.get("impact_label",      pd.Series(dtype=str)).fillna("").astype(str)
    ic = impact_df.get("impact_confidence", pd.Series(dtype=str)).fillna("").astype(str)

    at_risk_labels = {"Revenue at Risk", "Profit at Risk", "Potential Revenue at Risk"}

    return {
        "total_money_lost":          round(float(iv[il == "Money Lost"].sum()), 2),
        "total_at_risk":             round(float(iv[il.isin(at_risk_labels)].sum()), 2),
        "n_operational_risk":        int((il == "Operational Risk").sum()),
        "n_data_quality":            int((il == "Data Quality Issue").sum()),
        "n_high_impact_confidence":  int((ic == "High").sum()),
        "days_horizon":              DEFAULT_STOCKOUT_HORIZON,
    }


# ---------------------------------------------------------------------------
# Action Window
# ---------------------------------------------------------------------------

#: Impact labels that represent meaningful financial exposure.
_HIGH_IMPACT_LABELS = frozenset({
    "Revenue at Risk", "Profit at Risk", "Money Lost", "Potential Revenue at Risk",
})


def compute_action_windows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append an ``action_window`` column to a scored/impact-enriched alerts DataFrame.

    Categories (evaluated in priority order):
      Immediate — urgency_level High AND a financial impact label (revenue / profit / loss)
      Monitor   — urgency_level Low OR a non-monetary impact (Operational Risk / Data Quality)
      This Week — everything else (medium urgency or lower-confidence financial items)

    Returns a copy with the new column.  Does not mutate the input.
    """
    if df.empty:
        result = df.copy()
        result["action_window"] = pd.NA
        return result

    def _window(row: pd.Series) -> str:
        urgency = str(row.get("urgency_level") or "Low")
        label   = str(row.get("impact_label")  or "")
        if urgency == "High" and label in _HIGH_IMPACT_LABELS:
            return "Immediate"
        if urgency == "Low" or label in ("Operational Risk", "Data Quality Issue"):
            return "Monitor"
        return "This Week"

    result = df.copy()
    result["action_window"] = result.apply(_window, axis=1)
    return result


# ---------------------------------------------------------------------------
# Store-level narrative summary
# ---------------------------------------------------------------------------

def generate_store_summary(top_actions: pd.DataFrame, impact_summary: dict) -> str:
    """
    Return a 1–2 sentence store-level narrative for the Priority Actions header.

    Derives context from impact_summary totals and the action_window breakdown
    already present in top_actions (if computed).
    """
    if top_actions.empty:
        return "No priority actions identified this period."

    n_immediate = 0
    if "action_window" in top_actions.columns:
        n_immediate = int((top_actions["action_window"] == "Immediate").sum())

    total_at_risk  = float(impact_summary.get("total_at_risk",     0) or 0)
    total_lost     = float(impact_summary.get("total_money_lost",  0) or 0)
    n_ops          = int(  impact_summary.get("n_operational_risk", 0) or 0)
    horizon        = int(  impact_summary.get("days_horizon",       7) or 7)

    sentences: list[str] = []

    if n_immediate > 0 and (total_at_risk > 0 or total_lost > 0):
        combined = total_lost + total_at_risk
        sentences.append(
            f"{n_immediate} item{'s' if n_immediate != 1 else ''} "
            f"need{'s' if n_immediate == 1 else ''} immediate attention "
            f"with ${combined:,.0f} in financial exposure over the next {horizon} days."
        )
    elif total_at_risk > 0:
        sentences.append(
            f"${total_at_risk:,.0f} in revenue at risk across fast-moving items "
            f"over the next {horizon} days."
        )
    elif total_lost > 0:
        sentences.append(
            f"${total_lost:,.0f} actively lost on below-cost items — pricing review required."
        )

    if n_ops > 0:
        sentences.append(
            f"{n_ops} item{'s' if n_ops != 1 else ''} "
            f"require{'s' if n_ops == 1 else ''} a physical stock count before ordering."
        )

    if not sentences:
        n_total = len(top_actions)
        sentences.append(
            f"{n_total} item{'s' if n_total != 1 else ''} flagged for review this week — "
            "no critical financial exposure detected."
        )

    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Priority Engine
# ---------------------------------------------------------------------------

#: Weights used in the priority score formula (must sum to 1.0).
_PRIORITY_WEIGHTS = {
    "urgency": 0.35,    # highest — velocity + revenue combo is the strongest signal
    "revenue": 0.30,    # protects the store's highest-value SKUs first
    "action":  0.20,    # REORDER > VERIFY paths (actionability)
    "confidence": 0.15, # influences certainty of the recommendation
}

#: Ordinal mappings → [0, 1]
_UL_MAP  = {"High": 1.0, "Medium": 0.5, "Low": 0.0}
_AT_MAP  = {"REORDER": 1.0, "VERIFY + POSSIBLE ACTION": 0.6, "VERIFY ONLY": 0.3}
_CL_MAP  = {"High": 1.0, "Medium": 0.7, "Low": 0.3}


def compute_priority_scores(alerts: pd.DataFrame) -> pd.DataFrame:
    """
    Append a ``priority_score`` column to a restock_alerts DataFrame and
    return a copy sorted by that score descending.

    Formula (all inputs normalised to [0, 1] first):

        priority_score = 0.35 × urgency_norm(urgency_level)
                       + 0.30 × revenue_norm(total_sales or daily_velocity)
                       + 0.20 × action_norm(action_type)
                       + 0.15 × confidence_norm(confidence_level)

    ``priority_score`` is rounded to 4 d.p. and lives in [0, 1].
    Existing columns and sort orders are not mutated — a fresh copy is returned.
    """
    if alerts.empty:
        return alerts.copy()

    result = alerts.copy()

    # urgency_level → 0.0 / 0.5 / 1.0
    if "urgency_level" in result.columns:
        ul_norm = result["urgency_level"].map(lambda x: _UL_MAP.get(str(x), 0.5))
    else:
        ul_norm = pd.Series(0.5, index=result.index)

    # revenue → min-max scaled within the alert set
    if "total_sales" in result.columns:
        rev = result["total_sales"].fillna(0).astype(float)
    else:
        rev = result["daily_velocity"].fillna(0).astype(float)
    rev_max = rev.max() if rev.max() > 0 else 1.0
    rev_norm = rev / rev_max

    # action_type → 0.3 / 0.6 / 1.0
    if "action_type" in result.columns:
        at_norm = result["action_type"].map(lambda x: _AT_MAP.get(str(x), 0.6))
    else:
        at_norm = pd.Series(1.0, index=result.index)

    # confidence_level → 0.3 / 0.7 / 1.0
    if "confidence_level" in result.columns:
        cl_norm = result["confidence_level"].map(lambda x: _CL_MAP.get(str(x), 0.7))
    else:
        cl_norm = pd.Series(1.0, index=result.index)

    w = _PRIORITY_WEIGHTS
    result["priority_score"] = (
        w["urgency"]    * ul_norm
        + w["revenue"]  * rev_norm
        + w["action"]   * at_norm
        + w["confidence"] * cl_norm
    ).round(4)

    return result.sort_values("priority_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Margin Analysis
# ---------------------------------------------------------------------------

def margin_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-item margin summary. Flags items with margin < 10% or negative margin.

    Returns DataFrame sorted by avg_margin_pct ascending (worst first).
    """
    if "gross_margin_pct" not in df.columns:
        return pd.DataFrame()

    group_cols = ["item_name"]
    if "category" in df.columns:
        group_cols.append("category")

    result = (
        df.groupby(group_cols, as_index=False)
        .agg(
            avg_margin_pct=("gross_margin_pct", "mean"),
            total_sales=("total_sales", "sum") if "total_sales" in df.columns else ("units_sold", "count"),
            units_sold=("units_sold", "sum"),
        )
        .sort_values("avg_margin_pct")
        .reset_index(drop=True)
    )

    def _flag(m: float) -> str:
        if pd.isna(m):
            return "Unknown"
        if m < 0:
            return "Negative"
        if m < 10:
            return "Low (<10%)"
        if m < 25:
            return "Watch"
        return "OK"

    result["margin_flag"] = result["avg_margin_pct"].apply(_flag)
    return result


# ---------------------------------------------------------------------------
# Category Breakdown
# ---------------------------------------------------------------------------

def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregated metrics per category.

    Returns DataFrame sorted by total_sales descending.
    """
    if "category" not in df.columns:
        return pd.DataFrame()

    agg: dict = {
        "units_sold": "sum",
        "total_sales": "sum",
    }
    if "gross_margin_pct" in df.columns:
        agg["gross_margin_pct"] = "mean"

    result = (
        df.groupby("category", as_index=False)
        .agg(agg)
        .rename(columns={"gross_margin_pct": "avg_margin_pct"})
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )

    total_revenue = result["total_sales"].sum()
    result["revenue_share_pct"] = (result["total_sales"] / total_revenue * 100).round(1)
    return result


# ---------------------------------------------------------------------------
# Week-over-Week Comparison
# ---------------------------------------------------------------------------

def week_over_week(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    If data spans multiple ISO weeks, return a week-over-week comparison table.
    Returns None if only one week is present.
    """
    if "year_week" not in df.columns:
        return None

    weeks = df["year_week"].unique()
    if len(weeks) < 2:
        return None

    weekly = (
        df.groupby("year_week", as_index=False)
        .agg(
            total_revenue=("total_sales", "sum"),
            total_units=("units_sold", "sum"),
        )
        .sort_values("year_week")
    )

    weekly["revenue_change_pct"] = weekly["total_revenue"].pct_change() * 100
    weekly["units_change_pct"] = weekly["total_units"].pct_change() * 100
    return weekly


# ---------------------------------------------------------------------------
# Inventory Confidence
# ---------------------------------------------------------------------------

def inventory_confidence(
    df: pd.DataFrame,
    negative_inventory_counts: Optional[dict] = None,
    return_counts: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Wrapper around confidence.compute_item_confidence().

    Args:
        df: cleaned canonical DataFrame
        negative_inventory_counts: {item_name: count} where current_stock < 0
                                   (from cleaner.extract_inventory_signals)
        return_counts: {item_name: count} where units_sold < 0
                       (from cleaner.extract_return_signals)
    """
    return compute_item_confidence(
        df,
        negative_inventory_counts=negative_inventory_counts,
        return_counts=return_counts,
    )


# ---------------------------------------------------------------------------
# Full metrics bundle
# ---------------------------------------------------------------------------

def compute_all(
    df: pd.DataFrame,
    negative_inventory_counts: Optional[dict] = None,
    return_counts: Optional[dict] = None,
    days_horizon: int = DEFAULT_STOCKOUT_HORIZON,
) -> dict:
    """
    Run all metric functions and return a single structured dict.
    This dict is passed to both the UI and the AI prompt builder.

    Args:
        df: cleaned canonical DataFrame
        negative_inventory_counts: {item_name: count} of negative stock rows
                                   from cleaner.extract_inventory_signals()
        return_counts: {item_name: count} of negative units_sold rows
                       from cleaner.extract_return_signals()
        days_horizon: forward-looking window in days for Revenue / Profit at Risk
                      estimates (default DEFAULT_STOCKOUT_HORIZON = 7).
                      Configurable via the UI sidebar.
    """
    conf_df = inventory_confidence(
        df,
        negative_inventory_counts=negative_inventory_counts,
        return_counts=return_counts,
    )

    # Build restock alerts → priority scores → impact estimates → action windows
    restock_df            = restock_alerts(df, confidence_df=conf_df)
    restock_with_priority = compute_priority_scores(restock_df)
    restock_with_impact   = compute_impact(restock_with_priority, df, days_horizon=days_horizon)
    restock_final         = compute_action_windows(restock_with_impact)

    # Store-level impact summary across ALL restock items (not just top 10)
    imp_summary = compute_impact_summary(restock_final)
    imp_summary["days_horizon"] = days_horizon  # override with actual value used

    # Top 10 priority-sorted items for the Priority Engine and AI prompt
    top_10 = restock_final.head(10).reset_index(drop=True)

    # Split into Do-These-First (top 3) and Next Priority (4–10)
    do_these_first = top_10.head(3).reset_index(drop=True)
    next_priority  = top_10.iloc[3:].reset_index(drop=True)

    # Store-level narrative summary line
    store_summary = generate_store_summary(top_10, imp_summary)

    return {
        "kpis": compute_kpis(df),
        "top_performers": top_performers(df),
        "slow_movers": slow_movers(df),
        "restock_alerts": restock_final,
        # Top 10 priority-sorted items (with impact and action_window)
        "top_actions":     top_10,
        "do_these_first":  do_these_first,
        "next_priority":   next_priority,
        "store_summary":   store_summary,
        "impact_summary":  imp_summary,
        "margin_analysis": margin_analysis(df),
        "category_breakdown": category_breakdown(df),
        "week_over_week":  week_over_week(df),
        "inventory_confidence": conf_df,
    }
