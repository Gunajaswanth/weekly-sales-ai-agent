"""
PDF report generation.

Tries WeasyPrint (full HTML/CSS layout) first; if WeasyPrint is unavailable
(common on Windows without GTK), falls back to ReportLab.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TEMPLATES_DIR = Path(__file__).parent.parent / "templates"


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def _bar_chart_bytes(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    color: str = "#2563eb",
    max_items: int = 10,
    figsize: tuple = (9, 4),
) -> bytes:
    """Render a horizontal bar chart and return PNG bytes."""
    data = df.head(max_items).copy()
    fig, ax = plt.subplots(figsize=figsize)
    labels = data[x_col].astype(str).str[:30]
    values = data[y_col]

    bars = ax.barh(labels[::-1], values[::-1], color=color, edgecolor="white")
    ax.set_xlabel(y_col.replace("_", " ").title())
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _pie_chart_bytes(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    figsize: tuple = (7, 5),
) -> bytes:
    """Render a pie chart and return PNG bytes."""
    data = df.head(8).copy()
    fig, ax = plt.subplots(figsize=figsize)
    wedge_props = {"linewidth": 1, "edgecolor": "white"}
    ax.pie(
        data[value_col],
        labels=data[label_col].astype(str).str[:20],
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops=wedge_props,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _png_to_data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode()


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

def _df_to_html_table(df: pd.DataFrame, float_fmt: str = "{:.2f}") -> str:
    """Render a DataFrame as a styled HTML table."""
    if df is None or df.empty:
        return "<p><em>No data available.</em></p>"

    # Format floats nicely
    df_display = df.copy()
    for col in df_display.select_dtypes(include="float").columns:
        df_display[col] = df_display[col].map(lambda v: f"{v:,.2f}" if pd.notna(v) else "—")

    header = "".join(
        f'<th>{c.replace("_", " ").title()}</th>' for c in df_display.columns
    )
    rows = ""
    for _, row in df_display.iterrows():
        cells = "".join(f"<td>{v}</td>" for v in row.values)
        rows += f"<tr>{cells}</tr>"

    return f"""
    <table>
      <thead><tr>{header}</tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


def render_html(
    metrics: dict,
    ai_result: Optional[dict],
    store_name: str = "My Store",
) -> str:
    """Build the full HTML string for the PDF."""
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    kpis = metrics.get("kpis", {})
    top_df: Optional[pd.DataFrame] = metrics.get("top_performers")
    slow_df: Optional[pd.DataFrame] = metrics.get("slow_movers")
    restock_df: Optional[pd.DataFrame] = metrics.get("restock_alerts")
    margin_df: Optional[pd.DataFrame] = metrics.get("margin_analysis")
    cat_df: Optional[pd.DataFrame] = metrics.get("category_breakdown")

    # Build chart images
    charts: dict[str, str] = {}
    if top_df is not None and not top_df.empty and "total_sales" in top_df.columns:
        charts["top_performers"] = _png_to_data_uri(
            _bar_chart_bytes(top_df, "item_name", "total_sales", "Top Performers by Revenue ($)")
        )
    if cat_df is not None and not cat_df.empty and "total_sales" in cat_df.columns:
        charts["category_pie"] = _png_to_data_uri(
            _pie_chart_bytes(cat_df, "category", "total_sales", "Revenue by Category")
        )

    # AI sections
    ai_sections: dict[str, str] = {}
    ai_error: Optional[str] = None
    if ai_result:
        ai_sections = ai_result.get("sections", {})
        ai_error = ai_result.get("error")

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("report.html")

    return template.render(
        store_name=store_name,
        kpis=kpis,
        top_table=_df_to_html_table(top_df.head(10) if top_df is not None else None),
        slow_table=_df_to_html_table(slow_df.head(10) if slow_df is not None else None),
        restock_table=_df_to_html_table(restock_df.head(10) if restock_df is not None else None),
        margin_table=_df_to_html_table(margin_df.head(10) if margin_df is not None else None),
        category_table=_df_to_html_table(cat_df if cat_df is not None else None),
        charts=charts,
        ai_sections=ai_sections,
        ai_error=ai_error,
    )


# ---------------------------------------------------------------------------
# PDF generation
# ---------------------------------------------------------------------------

def generate_pdf(
    metrics: dict,
    ai_result: Optional[dict] = None,
    store_name: str = "My Store",
) -> bytes:
    """
    Render the report as PDF bytes.

    Tries WeasyPrint first; falls back to ReportLab plain-text PDF.
    """
    html = render_html(metrics, ai_result, store_name)

    # --- WeasyPrint attempt ---
    try:
        from weasyprint import HTML as WeasyprintHTML
        pdf_bytes = WeasyprintHTML(string=html, base_url=str(TEMPLATES_DIR)).write_pdf()
        return pdf_bytes
    except Exception:
        pass

    # --- ReportLab fallback ---
    return _reportlab_fallback(metrics, ai_result, store_name)


def _reportlab_fallback(
    metrics: dict,
    ai_result: Optional[dict],
    store_name: str,
) -> bytes:
    """Generate a minimal PDF with ReportLab when WeasyPrint is unavailable."""
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    )
    from reportlab.lib import colors

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=LETTER, leftMargin=0.75 * inch, rightMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    story = []

    kpis = metrics.get("kpis", {})

    # Title
    story.append(Paragraph(f"Weekly Sales Report — {store_name}", styles["Title"]))
    story.append(Paragraph(
        f"Period: {kpis.get('date_from')} to {kpis.get('date_to')}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 0.2 * inch))

    # KPIs
    story.append(Paragraph("Key Performance Indicators", styles["Heading2"]))
    kpi_data = [
        ["Metric", "Value"],
        ["Total Revenue", f"${kpis.get('total_revenue', 0):,.2f}"],
        ["Total Units Sold", f"{kpis.get('total_units', 0):,}"],
        ["Unique Items", str(kpis.get("unique_items", 0))],
        ["Avg Gross Margin", (
            f"{kpis.get('avg_margin_pct', 0):.1f}%"
            if kpis.get("avg_margin_pct") is not None else "N/A"
        )],
        ["Top Category", str(kpis.get("top_category", "N/A"))],
    ]
    t = Table(kpi_data, colWidths=[3 * inch, 3 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563eb")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.2 * inch))

    def _add_df_section(title: str, df: Optional[pd.DataFrame]) -> None:
        if df is None or df.empty:
            return
        story.append(Paragraph(title, styles["Heading2"]))
        data = [list(df.columns)] + df.head(10).values.tolist()
        col_width = (7 * inch) / len(df.columns)
        tbl = Table(data, colWidths=[col_width] * len(df.columns))
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.15 * inch))

    _add_df_section("Top Performers", metrics.get("top_performers"))
    _add_df_section("Restock Alerts", metrics.get("restock_alerts"))
    _add_df_section("Slow Movers", metrics.get("slow_movers"))
    _add_df_section("Category Breakdown", metrics.get("category_breakdown"))

    # AI sections
    if ai_result and ai_result.get("sections"):
        story.append(Paragraph("AI Recommendations", styles["Heading1"]))
        for section_key, section_title in [
            ("executive_summary", "Executive Summary"),
            ("restock_recommendations", "Restock Recommendations"),
            ("slow_mover_actions", "Slow Mover Actions"),
            ("margin_concerns", "Margin Concerns"),
            ("strategic_recommendations", "Strategic Recommendations"),
        ]:
            content = ai_result["sections"].get(section_key, "")
            if content:
                story.append(Paragraph(section_title, styles["Heading2"]))
                for line in content.split("\n"):
                    line = line.strip()
                    if line:
                        story.append(Paragraph(line, styles["Normal"]))
                story.append(Spacer(1, 0.1 * inch))

    doc.build(story)
    buf.seek(0)
    return buf.read()
