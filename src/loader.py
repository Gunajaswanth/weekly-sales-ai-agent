"""
CSV ingestion and column auto-mapping for Bottle POS exports.

Canonical internal schema:
    date, item_name, sku, category, units_sold,
    unit_price, unit_cost, total_sales, vendor
"""

from __future__ import annotations

import io
from typing import Optional

import pandas as pd
from rapidfuzz import fuzz, process

# ---------------------------------------------------------------------------
# Canonical schema and known aliases
# ---------------------------------------------------------------------------

CANONICAL_COLUMNS = [
    "date",
    "item_name",
    "sku",
    "category",
    "units_sold",
    "unit_price",
    "unit_cost",
    "total_sales",
    "vendor",
    "current_stock",
]

# Each entry maps a canonical name → list of known aliases (lowercase)
COLUMN_ALIASES: dict[str, list[str]] = {
    "date": ["date", "transaction date", "sale date", "sold date", "trans date", "day"],
    "item_name": [
        "item name", "item", "product", "product name", "description",
        "name", "product description", "item description",
    ],
    "sku": [
        "sku", "item id", "item #", "product id", "upc", "barcode",
        "product sku", "item sku", "code",
    ],
    "category": [
        "category", "department", "dept", "type", "product type",
        "product category", "item category", "class",
    ],
    "units_sold": [
        "qty", "quantity", "units sold", "units", "sold", "amount sold",
        "quantity sold", "sales qty", "sale qty", "# sold",
    ],
    "unit_price": [
        "retail price", "retail", "price", "unit price", "sell price",
        "selling price", "sale price", "each price",
    ],
    "unit_cost": [
        "cost", "unit cost", "cogs", "item cost", "cost each",
        "purchase price", "buy price",
    ],
    "total_sales": [
        "total", "total sales", "revenue", "net sales", "amount",
        "total revenue", "total amount", "gross sales", "sales total",
        "ext price", "extended price",
    ],
    "vendor": [
        "vendor", "supplier", "brand", "distributor", "manufacturer",
        "vendor name", "supplier name",
    ],
    "current_stock": [
        "current stock", "on hand", "on-hand", "onhand", "inventory",
        "stock", "stock level", "qty on hand", "quantity on hand",
        "available", "available qty", "available quantity",
        "beginning inventory", "ending inventory", "end inventory",
        "stock on hand", "current inventory", "current qty",
    ],
}

# Required columns — app cannot function without these
REQUIRED_COLUMNS = {"date", "item_name", "units_sold", "unit_price"}


# ---------------------------------------------------------------------------
# Core mapping logic
# ---------------------------------------------------------------------------

def _build_alias_index() -> dict[str, str]:
    """Return a flat dict: alias_lower → canonical_name."""
    index: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            index[alias] = canonical
    return index


_ALIAS_INDEX = _build_alias_index()


def auto_map_columns(raw_columns: list[str], threshold: int = 80) -> dict[str, str]:
    """
    Attempt to map each raw CSV column to a canonical name.

    Returns a dict: raw_column → canonical_name (only confident matches).
    Uses exact alias lookup first, then rapidfuzz fuzzy matching as fallback.
    """
    mapping: dict[str, str] = {}
    used_canonicals: set[str] = set()

    for raw_col in raw_columns:
        normalized = raw_col.strip().lower()

        # 1. Exact alias match
        if normalized in _ALIAS_INDEX:
            canonical = _ALIAS_INDEX[normalized]
            if canonical not in used_canonicals:
                mapping[raw_col] = canonical
                used_canonicals.add(canonical)
                continue

        # 2. Fuzzy match against all known aliases
        all_aliases = list(_ALIAS_INDEX.keys())
        result = process.extractOne(
            normalized, all_aliases, scorer=fuzz.token_sort_ratio
        )
        if result and result[1] >= threshold:
            canonical = _ALIAS_INDEX[result[0]]
            if canonical not in used_canonicals:
                mapping[raw_col] = canonical
                used_canonicals.add(canonical)

    return mapping


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename columns according to mapping and drop unmapped columns."""
    # Only keep columns that have a mapping
    df = df[[col for col in df.columns if col in mapping]]
    df = df.rename(columns=mapping)
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_csv(source: str | bytes | io.BytesIO) -> pd.DataFrame:
    """
    Load a CSV from a file path or uploaded bytes.
    Returns raw DataFrame with original columns.
    """
    try:
        if isinstance(source, (bytes, io.BytesIO)):
            if isinstance(source, bytes):
                source = io.BytesIO(source)
            df = pd.read_csv(source, encoding="utf-8-sig")
        else:
            df = pd.read_csv(source, encoding="utf-8-sig")
    except UnicodeDecodeError:
        if isinstance(source, (bytes, io.BytesIO)):
            if isinstance(source, bytes):
                source = io.BytesIO(source)
            df = pd.read_csv(source, encoding="latin-1")
        else:
            df = pd.read_csv(source, encoding="latin-1")

    # Strip whitespace from column names
    df.columns = [c.strip() for c in df.columns]
    return df


def get_unmapped_columns(
    raw_columns: list[str], mapping: dict[str, str]
) -> list[str]:
    """Return columns that could not be auto-mapped."""
    return [c for c in raw_columns if c not in mapping]


def get_missing_canonicals(mapping: dict[str, str]) -> list[str]:
    """Return canonical columns not covered by current mapping."""
    mapped_canonicals = set(mapping.values())
    return [c for c in CANONICAL_COLUMNS if c not in mapped_canonicals]


def validate_required_columns(mapping: dict[str, str]) -> list[str]:
    """Return any required canonical columns that are missing from the mapping."""
    mapped = set(mapping.values())
    return [c for c in REQUIRED_COLUMNS if c not in mapped]


def ingest(
    source: str | bytes | io.BytesIO,
    user_overrides: Optional[dict[str, str]] = None,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """
    Full ingestion pipeline (without Streamlit dependency).

    Args:
        source: file path or uploaded bytes
        user_overrides: manually specified mappings {raw_col: canonical}

    Returns:
        (mapped_df, final_mapping, warnings)
        - mapped_df: DataFrame with canonical column names
        - final_mapping: the resolved column mapping used
        - warnings: list of human-readable warning strings
    """
    raw_df = load_csv(source)
    raw_columns = list(raw_df.columns)

    # Auto-map
    mapping = auto_map_columns(raw_columns)

    # Apply user overrides
    if user_overrides:
        mapping.update(user_overrides)

    warnings: list[str] = []

    missing_required = validate_required_columns(mapping)
    if missing_required:
        warnings.append(
            f"Required columns not mapped: {', '.join(missing_required)}. "
            "Please assign them manually."
        )

    mapped_df = apply_mapping(raw_df, mapping)

    # Derive total_sales if missing
    if "total_sales" not in mapped_df.columns:
        if "units_sold" in mapped_df.columns and "unit_price" in mapped_df.columns:
            try:
                mapped_df["total_sales"] = (
                    pd.to_numeric(mapped_df["units_sold"], errors="coerce")
                    * pd.to_numeric(mapped_df["unit_price"], errors="coerce")
                )
                warnings.append(
                    "Column 'total_sales' was derived from units_sold × unit_price."
                )
            except Exception:
                warnings.append("Could not derive 'total_sales'.")

    return mapped_df, mapping, warnings
