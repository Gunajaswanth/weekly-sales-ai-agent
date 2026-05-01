"""
Data cleaning and normalization for the mapped canonical DataFrame.

Handles:
- Date parsing (multiple formats)
- Numeric type coercion (strips $, commas, %)
- Null imputation and row dropping
- Negative value guards
- Derived column calculation (unit_cost from margin if absent)
"""

from __future__ import annotations

import re
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_currency(series: pd.Series) -> pd.Series:
    """Remove $, commas, spaces; convert to float."""
    return (
        series.astype(str)
        .str.replace(r"[\$,\s]", "", regex=True)
        .str.replace(r"[()]", "", regex=True)  # accounting negatives: (1.23)
        .pipe(lambda s: pd.to_numeric(s, errors="coerce"))
    )


def _parse_dates(series: pd.Series) -> pd.Series:
    """
    Try pandas' flexible date parser; fall back to common explicit formats.
    """
    formats = [
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%d/%m/%Y",
        "%Y/%m/%d",
        "%m/%d/%y",
        "%b %d %Y",
        "%B %d, %Y",
        "%d-%b-%Y",
    ]
    # Try infer first (infer_datetime_format removed in pandas 2.0)
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().sum() > 0:
        for fmt in formats:
            reparsed = pd.to_datetime(series, format=fmt, errors="coerce")
            # Prefer format that fills more nulls
            better = reparsed.notna() & parsed.isna()
            parsed = parsed.where(~better, reparsed)
    return parsed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Clean and normalise a mapped canonical DataFrame.

    Returns:
        (cleaned_df, warnings)
    """
    df = df.copy()
    warnings: list[str] = []

    original_len = len(df)

    # ---- Date ---------------------------------------------------------------
    if "date" in df.columns:
        df["date"] = _parse_dates(df["date"])
        bad_dates = df["date"].isna().sum()
        if bad_dates:
            warnings.append(
                f"{bad_dates} rows had unparseable dates and were dropped."
            )
        df = df.dropna(subset=["date"])

    # ---- Numeric columns ----------------------------------------------------
    numeric_cols = ["units_sold", "unit_price", "unit_cost", "total_sales"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = _strip_currency(df[col])

    # ---- Drop rows missing critical numeric data ----------------------------
    critical = [c for c in ["units_sold", "unit_price"] if c in df.columns]
    before = len(df)
    df = df.dropna(subset=critical)
    dropped = before - len(df)
    if dropped:
        warnings.append(
            f"{dropped} rows dropped due to missing units_sold or unit_price."
        )

    # ---- Guard against negative units_sold ----------------------------------
    if "units_sold" in df.columns:
        neg_mask = df["units_sold"] < 0
        if neg_mask.sum():
            warnings.append(
                f"{neg_mask.sum()} rows with negative units_sold were removed "
                "(likely refunds/voids — handle separately)."
            )
            df = df[~neg_mask]

    # ---- Derive total_sales if still missing --------------------------------
    if "total_sales" not in df.columns or df["total_sales"].isna().all():
        if "units_sold" in df.columns and "unit_price" in df.columns:
            df["total_sales"] = df["units_sold"] * df["unit_price"]
            warnings.append("total_sales derived from units_sold × unit_price.")
    else:
        # Fill any remaining nulls in total_sales
        null_total = df["total_sales"].isna()
        if null_total.sum() and "units_sold" in df.columns and "unit_price" in df.columns:
            df.loc[null_total, "total_sales"] = (
                df.loc[null_total, "units_sold"] * df.loc[null_total, "unit_price"]
            )

    # ---- Fill optional string columns with "Unknown" ------------------------
    for col in ["item_name", "category", "vendor", "sku"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    # ---- Derive gross_margin ------------------------------------------------
    if "unit_price" in df.columns and "unit_cost" in df.columns:
        price = df["unit_price"]
        cost = df["unit_cost"]
        df["gross_margin_pct"] = ((price - cost) / price.replace(0, pd.NA)) * 100
    elif "unit_price" in df.columns:
        # No cost data — margin unknown
        df["gross_margin_pct"] = pd.NA

    # ---- Summary warning ----------------------------------------------------
    removed_total = original_len - len(df)
    if removed_total:
        warnings.append(
            f"Total rows removed during cleaning: {removed_total} "
            f"(started with {original_len}, kept {len(df)})."
        )

    df = df.reset_index(drop=True)
    return df, warnings


def add_week_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add iso_week and year_week columns for grouping."""
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        df = df.copy()
        df["iso_week"] = df["date"].dt.isocalendar().week.astype(int)
        df["year"] = df["date"].dt.year
        df["year_week"] = (
            df["year"].astype(str) + "-W" + df["iso_week"].astype(str).str.zfill(2)
        )
    return df


# ---------------------------------------------------------------------------
# Pre-clean signal extraction (call BEFORE clean())
# ---------------------------------------------------------------------------

def extract_inventory_signals(df: pd.DataFrame) -> dict[str, int]:
    """
    Scan the mapped-but-not-yet-cleaned DataFrame for rows where the
    on-hand / current_stock column is NEGATIVE.

    Negative stock values are a genuine data-integrity problem — they indicate
    that the POS system recorded more units leaving than were ever received,
    suggesting receiving records are missing or the inventory module is
    misconfigured.

    Returns {item_name: count_of_negative_stock_rows}.
    Returns an empty dict if no current_stock column is present.

    Call this before clean() so evidence is not lost.
    """
    stock_col = None
    for candidate in ("current_stock", "inventory", "on_hand"):
        if candidate in df.columns:
            stock_col = candidate
            break

    if stock_col is None:
        return {}

    numeric = pd.to_numeric(df[stock_col], errors="coerce")
    neg_mask = numeric < 0

    if not neg_mask.any():
        return {}

    neg_df = df[neg_mask].copy()

    if "item_name" not in neg_df.columns:
        return {"_unknown": int(neg_mask.sum())}

    counts = neg_df.groupby("item_name").size().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def extract_return_signals(df: pd.DataFrame) -> dict[str, int]:
    """
    Scan the mapped-but-not-yet-cleaned DataFrame for rows where
    units_sold is NEGATIVE (i.e. returns, refunds, or POS corrections).

    These are normal business events and should NOT be conflated with
    negative inventory.  They are scored separately in confidence.py
    with a lighter penalty.

    Returns {item_name: count_of_return_rows}.

    Call this before clean() — the cleaner drops negative-qty rows.
    """
    if "units_sold" not in df.columns:
        return {}

    numeric = pd.to_numeric(df["units_sold"], errors="coerce")
    neg_mask = numeric < 0

    if not neg_mask.any():
        return {}

    neg_df = df[neg_mask].copy()

    if "item_name" not in neg_df.columns:
        return {"_unknown": int(neg_mask.sum())}

    counts = neg_df.groupby("item_name").size().to_dict()
    return {str(k): int(v) for k, v in counts.items()}
