# Weekly Sales AI Agent

**Turn your POS export into a ranked action list — with dollar values attached.**

Most point-of-sale systems show you what happened. This tool tells you what to do next: which items to reorder today, which to verify before ordering, which are bleeding margin, and how much money is at risk if you don't act.

---

## The Problem

POS dashboards show revenue, units sold, and inventory counts. They don't tell you:

- Which items to reorder *right now* vs. which can wait
- Whether your data is reliable enough to act on
- How much profit you lose if a fast-selling item stocks out this week
- Which items are selling *below cost* and need a pricing fix

You end up exporting a CSV, opening Excel, and making judgment calls without a framework.

---

## The Solution

This app processes your weekly sales CSV through a three-layer decision engine:

1. **Inventory Confidence Scoring** — scores each item's data quality (0–100) using six signals. Determines whether you can trust the numbers before you act on them.

2. **Impact Engine** — estimates the financial consequence of each situation: revenue at risk from potential stockouts, profit at risk when cost data is available, and active money being lost on below-cost items.

3. **Priority Engine** — combines urgency, revenue contribution, action type, and confidence into a single `priority_score` per item. Surfaces the top 10 actions, split into *Do These First* and *Next Priority*.

---

## Key Features

### 🎯 Priority Actions
- Top 10 items ranked by composite priority score
- Split into **Do These First** (top 3) and **Next Priority** (4–10)
- Store-level summary: total financial exposure in one sentence
- Tracks which items have appeared in top actions across multiple data loads (repeat issue counter)

### 💥 Impact Engine
| Label | Meaning |
|---|---|
| **Money Lost** | Item is selling below cost — active margin loss |
| **Profit at Risk** | Revenue minus cost at risk if item stocks out |
| **Revenue at Risk** | Revenue at risk when no cost data is available |
| **Potential Revenue at Risk** | Fast-moving item with unverified stock data |
| **Operational Risk** | Data too unreliable to estimate — physical count required |
| **Data Quality Issue** | Slow-moving item with uncertain data |

Each estimate is shown as a raw value and an **effective impact** (adjusted by data confidence).

### 🔎 Inventory Confidence Scoring
Six signals deduct from a 100-point score per item:

| Signal | Deduction |
|---|---|
| Negative inventory rows (stock went below zero) | −40 pts |
| Zero-sales rows in cleaned data | −30 pts |
| High day-to-day variance (CV > 1.5) | −20 pts |
| Sales spike (single day > 3× average) | −15 pts |
| Sparse data coverage (< 30% of period days) | −15 pts |
| Returns / correction transactions | −10 pts |

Classified as **High** (70–100), **Medium** (40–69), or **Low** (0–39).

### ⚡ Action Types
- **REORDER** — data is reliable, proceed with order
- **VERIFY + POSSIBLE ACTION** — verify current stock level first, then act
- **VERIFY ONLY** — data quality too low; physical count required before ordering

### 🗓 Action Window
- **Immediate** — High urgency + financial impact: act today
- **This Week** — Moderate urgency: schedule before the week ends
- **Monitor** — Low urgency or data quality issues: watch and verify

### 📊 Additional Tabs
- **Top Performers** — top 10 items by revenue with chart
- **Slow Movers** — bottom 15% within each category
- **Margin Analysis** — per-item gross margin flagged by health
- **Category Breakdown** — revenue share by category with pie chart
- **Week-over-Week** — trend comparison when multiple weeks are present
- **AI Recommendations** — GPT-4o analysis grounded in computed metrics (not raw data)
- **PDF Export** — downloadable report with all sections

---

## Screenshots

> **Priority Actions — Do These First**
> *(Add screenshot here)*

> **Impact Engine Cards with Action Window Badges**
> *(Add screenshot here)*

> **Inventory Confidence Tab**
> *(Add screenshot here)*

> **Restock Alerts Table**
> *(Add screenshot here)*

---

## How It Works

```
CSV Upload
    │
    ▼
Column Mapping (fuzzy auto-map + manual override)
    │
    ▼
Data Cleaning (type coercion, date parsing, negative row signals)
    │
    ├──► Inventory Confidence Scoring (6 signals → 0–100 score)
    │
    ├──► Restock Alerts (top 15% by daily velocity)
    │         │
    │         ├──► Priority Scores (urgency × revenue × action × confidence)
    │         │
    │         ├──► Impact Engine (Money Lost / Profit at Risk / Revenue at Risk)
    │         │
    │         └──► Action Windows (Immediate / This Week / Monitor)
    │
    ├──► Slow Movers, Margin Analysis, Category Breakdown
    │
    └──► AI Prompt (GPT-4o) → structured recommendations + PDF
```

---

## Running Locally

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows note:** WeasyPrint (used for rich PDF export) requires the GTK runtime.
> If GTK is not installed, the app automatically falls back to ReportLab — no action needed.

### 2. Configure environment (optional — needed for AI recommendations)

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI key:

```
OPENAI_API_KEY=your_api_key_here
STORE_NAME=My Bottle Shop
```

### 3. Run the app

```bash
streamlit run app.py
```

On Windows with the `py` launcher:

```bash
py -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

The app loads with built-in sample data by default — no CSV required to explore the UI.

---

## Project Structure

```
weekly-sales-ai-agent/
├── app.py                  # Streamlit entry point and UI
├── requirements.txt
├── .env.example            # Copy to .env and add your API key
│
├── src/
│   ├── loader.py           # CSV ingestion + fuzzy column mapping
│   ├── cleaner.py          # Cleaning, date parsing, signal extraction
│   ├── confidence.py       # Inventory confidence scoring (6 signals)
│   ├── metrics.py          # Priority Engine, Impact Engine, all metrics
│   ├── ai_agent.py         # GPT-4o prompt builder and response parser
│   └── report.py           # PDF export (WeasyPrint → ReportLab fallback)
│
├── templates/
│   └── report.html         # Jinja2 HTML template for PDF
│
├── data/
│   └── sample.csv          # Built-in demo data (Bottle POS format)
│
├── sample_data/            # Place your own CSV exports here
└── outputs/                # Generated PDFs land here (gitignored)
```

---

## Column Mapping

The app auto-maps CSV columns using fuzzy string matching. If a column can't be confidently matched, a dropdown appears so you can assign it manually — no reformatting required.

| Internal name | Typical Bottle POS variants |
|---|---|
| `date` | Date, Transaction Date, Sale Date |
| `item_name` | Item Name, Product, Description |
| `category` | Category, Department, Type |
| `units_sold` | Qty, Quantity, Units Sold, Sold |
| `unit_price` | Price, Retail, Unit Price |
| `unit_cost` | Cost, Unit Cost, COGS |
| `total_sales` | Total, Revenue, Net Sales, Amount |
| `vendor` | Vendor, Supplier, Brand |

`total_sales` is derived automatically as `units_sold × unit_price` if missing.

---

## Tech Stack

| Component | Library |
|---|---|
| UI | [Streamlit](https://streamlit.io) |
| Data processing | [pandas](https://pandas.pydata.org), [numpy](https://numpy.org) |
| Charts | [Plotly](https://plotly.com/python/) |
| Column fuzzy matching | [RapidFuzz](https://github.com/maxbachmann/RapidFuzz) |
| AI recommendations | [OpenAI Python SDK](https://github.com/openai/openai-python) (GPT-4o) |
| PDF export | [WeasyPrint](https://weasyprint.org) / [ReportLab](https://www.reportlab.com) fallback |
| Template rendering | [Jinja2](https://jinja.palletsprojects.com) |

---

## Notes

- **Prototype** — built to solve a real workflow problem for independent bottle shops and similar POS-heavy retail. Not production-hardened.
- **Works with messy data** — the confidence scoring system is specifically designed to surface data quality issues rather than silently produce bad recommendations.
- **No AI required** — the full Priority Engine and Impact Engine run without an OpenAI key. AI recommendations are an optional layer on top.
- **Sample data included** — the built-in demo CSV lets you explore all features immediately after install.

---

## License

MIT — see [LICENSE](LICENSE).
