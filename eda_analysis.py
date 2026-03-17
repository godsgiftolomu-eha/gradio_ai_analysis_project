"""
eda_analysis.py — Exploratory Data Analysis Module
====================================================
Provides all EDA functions for the Product dataset.

Each public function either:
  • Returns a Plotly Figure  → can be rendered directly in Gradio gr.Plot()
  • Returns a DataFrame      → can be shown in gr.Dataframe()
  • Returns a plain dict     → summary statistics for display

Usage
-----
    from eda_analysis import load_data, create_rag_subset, plot_price_distribution
    df = load_data("products-1000.csv")
    fig = plot_price_distribution(df)
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────── Shared style ────────────────────────────────────
_TEMPLATE = "plotly_white"          # consistent Plotly theme across all charts
_FONT_FAMILY = "Inter, sans-serif"

def _base_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply a uniform layout to every figure for a cohesive look."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, family=_FONT_FAMILY)),
        height=height,
        template=_TEMPLATE,
        margin=dict(l=50, r=30, t=60, b=50),
        font=dict(family=_FONT_FAMILY, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & VALIDATION
# ═════════════════════════════════════════════════════════════════════════════

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the product CSV and perform lightweight validation.

    Returns
    -------
    pd.DataFrame with the original 13 columns and 1 000 rows.
    """
    df = pd.read_csv(filepath)

    # Ensure numeric columns are cast correctly
    for col in ["Price", "Stock", "EAN", "Internal ID", "Index"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())

    print(f"[EDA] Loaded {len(df):,} rows × {df.shape[1]} columns from {filepath}")
    return df


def get_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a human-readable summary DataFrame shown on the Overview tab.

    Covers:
    • Row / column count
    • Missing values per column
    • Unique value counts
    • Basic statistics for numeric columns
    """
    rows = []
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        n_unique  = int(df[col].nunique())
        dtype     = str(df[col].dtype)
        if pd.api.types.is_numeric_dtype(df[col]):
            rows.append({
                "Column":   col,
                "Dtype":    dtype,
                "Missing":  n_missing,
                "Unique":   n_unique,
                "Min":      round(df[col].min(), 2),
                "Max":      round(df[col].max(), 2),
                "Mean":     round(df[col].mean(), 2),
                "Std":      round(df[col].std(), 2),
            })
        else:
            rows.append({
                "Column":   col,
                "Dtype":    dtype,
                "Missing":  n_missing,
                "Unique":   n_unique,
                "Min":      df[col].mode()[0] if n_unique > 0 else "—",
                "Max":      "—",
                "Mean":     "—",
                "Std":      "—",
            })
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# 2. RAG SUBSET — remove identifier columns to reduce PII exposure
# ═════════════════════════════════════════════════════════════════════════════

def create_rag_subset(df: pd.DataFrame, output_path: str) -> pd.DataFrame:
    """
    Create a privacy-safe subset of the dataset for the RAG vector store.

    Columns removed
    ---------------
    • EAN          — 13-digit product barcode (unique identifier)
    • Internal ID  — internal system reference number

    The resulting CSV is saved to ``output_path`` and also returned.
    """
    # Columns to keep (everything except the two identifier columns)
    keep_cols = [c for c in df.columns if c not in ("EAN", "Internal ID")]
    df_rag = df[keep_cols].copy()

    df_rag.to_csv(output_path, index=False)
    print(f"[EDA] RAG subset saved to: {output_path}  ({len(df_rag)} rows, {len(keep_cols)} cols)")
    return df_rag


# ═════════════════════════════════════════════════════════════════════════════
# 3. PRICE & STOCK DISTRIBUTIONS
# ═════════════════════════════════════════════════════════════════════════════

def plot_price_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Side-by-side histogram (with rug) and box plot for the Price column.
    Gives a quick sense of the price range and skewness.
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Price Histogram", "Price Box Plot"],
        column_widths=[0.65, 0.35],
    )

    # Histogram
    fig.add_trace(
        go.Histogram(
            x=df["Price"], nbinsx=40,
            marker_color="#636EFA", opacity=0.8,
            name="Count",
        ),
        row=1, col=1,
    )

    # Box plot with individual points (strip)
    fig.add_trace(
        go.Box(
            y=df["Price"], name="Price",
            marker_color="#EF553B",
            boxmean="sd",          # show mean ± std
            boxpoints="outliers",
        ),
        row=1, col=2,
    )

    fig.update_xaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Count",       row=1, col=1)
    fig.update_yaxes(title_text="Price (USD)", row=1, col=2)

    return _base_layout(fig, "Price Distribution", height=420)


def plot_stock_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Histogram and box plot for the Stock (inventory) column.
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Stock Histogram", "Stock Box Plot"],
        column_widths=[0.65, 0.35],
    )

    fig.add_trace(
        go.Histogram(
            x=df["Stock"], nbinsx=40,
            marker_color="#00CC96", opacity=0.8,
            name="Count",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Box(
            y=df["Stock"], name="Stock",
            marker_color="#AB63FA",
            boxmean="sd",
            boxpoints="outliers",
        ),
        row=1, col=2,
    )

    fig.update_xaxes(title_text="Stock (units)", row=1, col=1)
    fig.update_yaxes(title_text="Count",         row=1, col=1)
    fig.update_yaxes(title_text="Stock (units)", row=1, col=2)

    return _base_layout(fig, "Stock / Inventory Distribution", height=420)


def plot_price_range_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Donut chart breaking products into three price tiers:
      Budget (<$250) | Mid-Range ($250–$600) | Premium (>$600)
    """
    price_labels = pd.cut(
        df["Price"],
        bins=[0, 250, 600, 1_000],
        labels=["Budget  (<$250)", "Mid-Range  ($250–$600)", "Premium  (>$600)"],
    )
    counts = price_labels.value_counts().sort_index()

    fig = go.Figure(go.Pie(
        labels=counts.index.astype(str),
        values=counts.values,
        hole=0.45,
        marker=dict(colors=["#00CC96", "#636EFA", "#EF553B"]),
        textinfo="label+percent+value",
        hoverinfo="label+percent+value",
    ))

    return _base_layout(fig, "Price Tier Distribution (Budget / Mid-Range / Premium)", height=400)


# ═════════════════════════════════════════════════════════════════════════════
# 4. CATEGORY & AVAILABILITY
# ═════════════════════════════════════════════════════════════════════════════

def plot_category_analysis(df: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar chart showing:
      • Number of products per category (bar length)
      • Average price per category   (colour gradient)

    Sorted by product count (descending) so the most represented
    categories appear at the top.
    """
    cat_stats = (
        df.groupby("Category")
        .agg(Count=("Name", "count"), Avg_Price=("Price", "mean"))
        .reset_index()
        .sort_values("Count", ascending=True)   # ascending so highest is at top
    )
    cat_stats["Avg_Price"] = cat_stats["Avg_Price"].round(2)

    fig = px.bar(
        cat_stats,
        x="Count", y="Category",
        orientation="h",
        color="Avg_Price",
        color_continuous_scale="Teal",
        hover_data={"Avg_Price": True, "Count": True},
        labels={"Count": "Number of Products", "Avg_Price": "Avg Price (USD)"},
        text="Count",
    )
    fig.update_traces(textposition="outside")
    fig.update_coloraxes(colorbar_title="Avg Price<br>(USD)")

    return _base_layout(fig, "Products by Category (colour = average price)", height=700)


def plot_availability_breakdown(df: pd.DataFrame) -> go.Figure:
    """
    Side-by-side donut chart + bar chart for the 6 availability statuses.
    """
    avail_counts = df["Availability"].value_counts().reset_index()
    avail_counts.columns = ["Availability", "Count"]

    # Define distinct colours for each status
    colour_map = {
        "in_stock":      "#00CC96",
        "out_of_stock":  "#EF553B",
        "limited_stock": "#FFA15A",
        "backorder":     "#636EFA",
        "pre_order":     "#AB63FA",
        "discontinued":  "#B6B6B6",
    }
    colours = avail_counts["Availability"].map(colour_map).fillna("#999").tolist()

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}]],
        subplot_titles=["Share by Status", "Count by Status"],
        column_widths=[0.45, 0.55],
    )

    # Donut
    fig.add_trace(
        go.Pie(
            labels=avail_counts["Availability"],
            values=avail_counts["Count"],
            hole=0.45,
            marker_colors=colours,
            textinfo="label+percent",
        ),
        row=1, col=1,
    )

    # Sorted bar
    sorted_avail = avail_counts.sort_values("Count", ascending=False)
    fig.add_trace(
        go.Bar(
            x=sorted_avail["Availability"],
            y=sorted_avail["Count"],
            marker_color=[colour_map.get(a, "#999") for a in sorted_avail["Availability"]],
            text=sorted_avail["Count"],
            textposition="outside",
        ),
        row=1, col=2,
    )

    fig.update_yaxes(title_text="Count", row=1, col=2)

    return _base_layout(fig, "Product Availability Breakdown", height=430)


def plot_price_by_category(df: pd.DataFrame) -> go.Figure:
    """
    Box plot of Price for each category — reveals price spread and outliers.
    Categories sorted by median price (descending).
    """
    medians = df.groupby("Category")["Price"].median().sort_values(ascending=False)
    ordered_cats = medians.index.tolist()

    fig = px.box(
        df,
        x="Category", y="Price",
        category_orders={"Category": ordered_cats},
        color="Category",
        color_discrete_sequence=px.colors.qualitative.Alphabet,
        points="outliers",
        labels={"Price": "Price (USD)"},
    )
    fig.update_xaxes(tickangle=-45)
    fig.update_layout(showlegend=False)

    return _base_layout(fig, "Price Distribution by Category (sorted by median)", height=520)


def plot_price_vs_availability(df: pd.DataFrame) -> go.Figure:
    """
    Violin plot comparing price distributions across availability statuses.
    Helps spot whether price correlates with stock status.
    """
    colour_map = {
        "in_stock":      "#00CC96",
        "out_of_stock":  "#EF553B",
        "limited_stock": "#FFA15A",
        "backorder":     "#636EFA",
        "pre_order":     "#AB63FA",
        "discontinued":  "#B6B6B6",
    }

    fig = px.violin(
        df,
        x="Availability", y="Price",
        color="Availability",
        color_discrete_map=colour_map,
        box=True,           # embed box-plot inside violin
        points="outliers",
        labels={"Price": "Price (USD)"},
    )
    fig.update_layout(showlegend=False)

    return _base_layout(fig, "Price Distribution by Availability Status", height=450)


# ═════════════════════════════════════════════════════════════════════════════
# 5. BRANDS, COLORS & SIZES
# ═════════════════════════════════════════════════════════════════════════════

def plot_top_brands(df: pd.DataFrame, n: int = 20) -> go.Figure:
    """
    Horizontal bar chart showing the top-N brands by product count.
    """
    top_brands = (
        df["Brand"].value_counts().head(n).reset_index()
    )
    top_brands.columns = ["Brand", "Count"]
    top_brands = top_brands.sort_values("Count", ascending=True)

    fig = px.bar(
        top_brands,
        x="Count", y="Brand",
        orientation="h",
        color="Count",
        color_continuous_scale="Blues",
        text="Count",
        labels={"Count": "Number of Products"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, coloraxis_showscale=False)

    return _base_layout(fig, f"Top {n} Brands by Product Count", height=520)


def plot_top_colors(df: pd.DataFrame, n: int = 20) -> go.Figure:
    """
    Bar chart of the top-N colours in the catalogue.
    Bars are coloured using plotly's named-colour closest match where possible.
    """
    top_colors = (
        df["Color"].value_counts().head(n).reset_index()
    )
    top_colors.columns = ["Color", "Count"]
    top_colors = top_colors.sort_values("Count", ascending=False)

    fig = px.bar(
        top_colors,
        x="Color", y="Count",
        color="Color",
        color_discrete_sequence=px.colors.qualitative.Light24,
        text="Count",
        labels={"Count": "Number of Products"},
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(tickangle=-40)
    fig.update_layout(showlegend=False)

    return _base_layout(fig, f"Top {n} Most Common Product Colors", height=430)


def plot_size_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Sorted bar chart of product sizes — useful for spotting dominant sizes.
    """
    size_counts = df["Size"].value_counts().reset_index()
    size_counts.columns = ["Size", "Count"]
    size_counts = size_counts.sort_values("Count", ascending=False)

    fig = px.bar(
        size_counts,
        x="Size", y="Count",
        color="Count",
        color_continuous_scale="Purples",
        text="Count",
        labels={"Count": "Number of Products"},
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(tickangle=-30)
    fig.update_layout(coloraxis_showscale=False)

    return _base_layout(fig, "Product Size Distribution", height=420)


# ═════════════════════════════════════════════════════════════════════════════
# 6. CORRELATION & ADVANCED VIEWS
# ═════════════════════════════════════════════════════════════════════════════

def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Pearson correlation heatmap for numeric features.
    Availability is label-encoded to an integer so it can be included.
    """
    from sklearn.preprocessing import LabelEncoder

    df_num = df[["Price", "Stock"]].copy()

    # Encode Availability as an integer for correlation purposes
    le = LabelEncoder()
    df_num["Availability_enc"] = le.fit_transform(df["Availability"])

    # Encode Category frequency as a numeric proxy
    cat_freq = df["Category"].map(df["Category"].value_counts())
    df_num["Category_freq"] = cat_freq

    corr = df_num.corr().round(3)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        aspect="auto",
        labels={"color": "Pearson r"},
    )
    fig.update_traces(textfont_size=13)

    return _base_layout(fig, "Pearson Correlation Heatmap (numeric features)", height=420)


def plot_price_stock_scatter(df: pd.DataFrame) -> go.Figure:
    """
    Scatter plot of Price vs Stock, coloured by Availability status.
    Helps reveal whether high/low stock items cluster at certain price points.
    """
    colour_map = {
        "in_stock":      "#00CC96",
        "out_of_stock":  "#EF553B",
        "limited_stock": "#FFA15A",
        "backorder":     "#636EFA",
        "pre_order":     "#AB63FA",
        "discontinued":  "#B6B6B6",
    }

    fig = px.scatter(
        df,
        x="Price", y="Stock",
        color="Availability",
        color_discrete_map=colour_map,
        hover_data=["Name", "Category", "Brand"],
        opacity=0.65,
        labels={"Price": "Price (USD)", "Stock": "Units in Stock"},
    )

    return _base_layout(fig, "Price vs. Stock — coloured by Availability", height=450)


def plot_avg_price_per_availability(df: pd.DataFrame) -> go.Figure:
    """
    Grouped bar chart: average price AND average stock for each availability status.
    Uses a dual-axis layout so both metrics can be compared on one chart.
    """
    summary = (
        df.groupby("Availability")
        .agg(Avg_Price=("Price", "mean"), Avg_Stock=("Stock", "mean"))
        .reset_index()
        .sort_values("Avg_Price", ascending=False)
    )
    summary["Avg_Price"] = summary["Avg_Price"].round(2)
    summary["Avg_Stock"] = summary["Avg_Stock"].round(1)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=summary["Availability"], y=summary["Avg_Price"],
            name="Avg Price (USD)",
            marker_color="#636EFA", text=summary["Avg_Price"],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=summary["Availability"], y=summary["Avg_Stock"],
            name="Avg Stock", mode="lines+markers",
            marker=dict(size=9), line=dict(color="#EF553B", width=2.5),
        ),
        secondary_y=True,
    )

    fig.update_yaxes(title_text="Avg Price (USD)",   secondary_y=False)
    fig.update_yaxes(title_text="Avg Stock (units)", secondary_y=True)

    return _base_layout(fig, "Average Price & Stock per Availability Status", height=430)


def plot_category_availability_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Heatmap: count of products per (Category × Availability) cell.
    Shows which categories dominate each availability status.
    """
    pivot = (
        df.groupby(["Category", "Availability"])
        .size()
        .unstack(fill_value=0)
    )

    fig = px.imshow(
        pivot,
        color_continuous_scale="YlOrRd",
        aspect="auto",
        text_auto=True,
        labels={"color": "# Products"},
    )
    fig.update_traces(textfont_size=9)
    fig.update_xaxes(tickangle=-35)

    return _base_layout(
        fig, "Category × Availability Heatmap (product count)", height=700
    )
