"""
Inventory confidence scoring.

Computes a data-quality score (0–100) per item from six signal groups,
then classifies each item as High / Medium / Low confidence.

High confidence  (70–100): data is reliable → strong restock recommendation
Medium confidence (40–69): some anomalies → verify stock level before ordering
Low confidence    ( 0–39): multiple issues → physical count before any order

Signals and maximum point deductions:
  1. negative_inventory   — current_stock/on-hand column contains negative
                            values → serious data-integrity problem           (-40)
  2. returns_corrections  — units_sold < 0 rows exist (returns/refunds/voids)
                            → normal business event, light penalty             (-10)
  3. zero_sales_days      — item has rows with units_sold == 0 in cleaned data (-30)
  4. high_variance        — day-to-day CV > 1.5 (-20); moderate CV 0.8–1.5   (-10)
  5. sales_spike          — single day > 3× avg daily units for that item     (-15)
  6. sparse_coverage      — item present on < 30% of period days              (-15)

Note on signal separation:
  negative_inventory (signal 1) measures whether the store's on-hand stock
  count went below zero — indicating missing receiving records or a
  misconfigured inventory module.

  returns_corrections (signal 2) measures whether any sales transactions
  had negative quantities — which is expected for refunds and corrections.
  These are NOT evidence of inventory inaccuracy by themselves.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Thresholds (module-level constants for easy tuning)
# ---------------------------------------------------------------------------

SCORE_HIGH = 70
SCORE_MEDIUM = 40

DEDUCTION_NEGATIVE_INV = 40    # stock column went negative — serious integrity issue
DEDUCTION_RETURNS = 10         # units_sold < 0 rows exist — legitimate, light penalty
DEDUCTION_ZERO_DAYS = 30       # item has zero-qty rows in cleaned data
DEDUCTION_HIGH_CV = 20         # day-to-day coefficient of variation > 1.5
DEDUCTION_MOD_CV = 10          # CV 0.8–1.5
CV_HIGH_THRESHOLD = 1.5
CV_MOD_THRESHOLD = 0.8
DEDUCTION_SPIKE = 15           # single day > 3× item's daily average
SPIKE_MULTIPLIER = 3.0
DEDUCTION_SPARSE = 15          # item present on < 30% of period days
SPARSE_THRESHOLD = 0.30


# ---------------------------------------------------------------------------
# Classification and action helpers
# ---------------------------------------------------------------------------

def _classify(score: float) -> str:
    if score >= SCORE_HIGH:
        return "High"
    if score >= SCORE_MEDIUM:
        return "Medium"
    return "Low"


def _action_text(level: str) -> str:
    return {
        "High": "Order now — high data reliability",
        "Medium": "Verify stock level, then reorder if confirmed low",
        "Low": "Conduct physical count before ordering",
    }[level]


def _action_type(level: str) -> str:
    """
    Structured action code derived from confidence level.
      High   → REORDER             (data is reliable, proceed with order)
      Medium → VERIFY + POSSIBLE ACTION  (verify first, then act)
      Low    → VERIFY ONLY         (data issues too severe to order blind)
    """
    return {
        "High": "REORDER",
        "Medium": "VERIFY + POSSIBLE ACTION",
        "Low": "VERIFY ONLY",
    }[level]


# ---------------------------------------------------------------------------
# Per-item signal computation
# ---------------------------------------------------------------------------

def _per_item_signals(
    df: pd.DataFrame,
    negative_inventory_counts: Optional[dict[str, int]],
    return_counts: Optional[dict[str, int]],
    total_days: int,
) -> pd.DataFrame:
    """
    For each item, evaluate all six signals and compute the final score.

    Args:
        df: cleaned canonical DataFrame
        negative_inventory_counts: {item_name: count} of negative stock rows
                                   from extract_inventory_signals() — or None
                                   if no stock column is present in the CSV
        return_counts: {item_name: count} of negative units_sold rows
                       from extract_return_signals()
        total_days: number of calendar days in the reporting period
    """
    if "item_name" not in df.columns or "units_sold" not in df.columns:
        return pd.DataFrame()

    has_date = "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"])

    records = []
    for item, grp in df.groupby("item_name"):
        score = 100
        triggered: list[str] = []

        # ---- Signal 1: Negative Inventory ----------------------------------
        # Source: current_stock/on-hand column had values < 0 in raw data.
        # Indicates the POS oversold beyond recorded stock — a data integrity
        # problem unrelated to sales transaction accuracy.
        neg_inv_count = (negative_inventory_counts or {}).get(str(item), 0)
        if neg_inv_count > 0:
            score -= DEDUCTION_NEGATIVE_INV
            triggered.append(f"Negative Inventory ({neg_inv_count} rows)")

        # ---- Signal 2: Returns / Corrections --------------------------------
        # Source: units_sold < 0 in raw sales data.
        # These are legitimate refunds, returns, or POS void corrections —
        # not evidence of inventory inaccuracy. Light penalty only.
        ret_count = (return_counts or {}).get(str(item), 0)
        if ret_count > 0:
            score -= DEDUCTION_RETURNS
            triggered.append(f"Returns/Corrections ({ret_count} transactions)")

        # ---- Signal 3: Zero-sales rows -------------------------------------
        zero_rows = int((grp["units_sold"] == 0).sum())
        if zero_rows > 0:
            score -= DEDUCTION_ZERO_DAYS
            triggered.append(f"Zero-Sales Rows ({zero_rows} rows)")

        # ---- Signal 4: High day-to-day variance ----------------------------
        if has_date:
            daily = grp.groupby("date")["units_sold"].sum()
        else:
            daily = grp["units_sold"]

        if len(daily) > 1 and daily.mean() > 0:
            cv = float(daily.std() / daily.mean())
            if cv > CV_HIGH_THRESHOLD:
                score -= DEDUCTION_HIGH_CV
                triggered.append(f"High Variance (CV={cv:.2f})")
            elif cv > CV_MOD_THRESHOLD:
                score -= DEDUCTION_MOD_CV
                triggered.append(f"Moderate Variance (CV={cv:.2f})")
        else:
            cv = 0.0

        # ---- Signal 5: Sales spike ----------------------------------------
        if len(daily) > 0 and daily.mean() > 0:
            spike_ratio = float(daily.max() / daily.mean())
            if spike_ratio > SPIKE_MULTIPLIER:
                score -= DEDUCTION_SPIKE
                triggered.append(f"Sales Spike ({spike_ratio:.1f}x avg)")
        else:
            spike_ratio = 1.0

        # ---- Signal 6: Sparse coverage -------------------------------------
        if has_date and total_days > 0:
            days_present = int(grp["date"].nunique())
            coverage = days_present / total_days
            if coverage < SPARSE_THRESHOLD:
                score -= DEDUCTION_SPARSE
                triggered.append(f"Sparse Coverage ({coverage:.0%} of days)")
        else:
            coverage = 1.0

        score = max(0, score)
        level = _classify(score)

        records.append({
            "item_name": item,
            "confidence_score": score,
            "confidence_level": level,
            "action_type": _action_type(level),
            "recommended_action": _action_text(level),
            "signals_triggered": "; ".join(triggered) if triggered else "none",
            # raw values kept for debugging / tooltip display
            "_neg_inv_rows": neg_inv_count,
            "_return_rows": ret_count,
            "_zero_rows": zero_rows,
            "_cv": round(cv, 3),
            "_spike_ratio": round(spike_ratio, 2),
        })

    result = pd.DataFrame(records)
    if result.empty:
        return result

    result = result.sort_values("confidence_score").reset_index(drop=True)
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_item_confidence(
    df: pd.DataFrame,
    negative_inventory_counts: Optional[dict[str, int]] = None,
    return_counts: Optional[dict[str, int]] = None,
) -> pd.DataFrame:
    """
    Compute inventory confidence score for every item in the cleaned DataFrame.

    Args:
        df: cleaned canonical DataFrame
        negative_inventory_counts: {item_name: count} of rows where the
            on-hand/current_stock column was negative in the raw data.
            Produced by cleaner.extract_inventory_signals().
            Pass None (or omit) if no stock column exists in the CSV.
        return_counts: {item_name: count} of rows where units_sold was
            negative in the raw data (returns / refunds / POS corrections).
            Produced by cleaner.extract_return_signals().

    Returns:
        DataFrame with columns:
            item_name, confidence_score, confidence_level, action_type,
            recommended_action, signals_triggered
        (internal _* columns also present for debugging)
    """
    total_days = 1
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        delta = (df["date"].max() - df["date"].min()).days
        total_days = max(delta, 1)

    return _per_item_signals(df, negative_inventory_counts, return_counts, total_days)


def confidence_summary(conf_df: pd.DataFrame) -> dict:
    """
    Aggregate counts and percentages by confidence level.
    Returns dict suitable for KPI display.
    """
    if conf_df is None or conf_df.empty:
        return {"high": 0, "medium": 0, "low": 0, "total": 0}

    counts = conf_df["confidence_level"].value_counts().to_dict()
    total = len(conf_df)
    return {
        "high": int(counts.get("High", 0)),
        "medium": int(counts.get("Medium", 0)),
        "low": int(counts.get("Low", 0)),
        "total": total,
        "high_pct": round(counts.get("High", 0) / total * 100, 1),
        "medium_pct": round(counts.get("Medium", 0) / total * 100, 1),
        "low_pct": round(counts.get("Low", 0) / total * 100, 1),
    }
