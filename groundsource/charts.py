"""Chart generators for Groundsource analysis. LinkedIn-worthy matplotlib charts."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# Consistent style for all charts
STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.family": "sans-serif",
    "font.size": 11,
}


def _apply_style():
    plt.rcParams.update(STYLE)


def plot_hockey_stick(yearly_counts: pd.DataFrame, save_path: str = None) -> plt.Figure:
    """Chart 1: Total events per year — the 807x hockey stick.

    yearly_counts: DataFrame with columns [year, count]
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(yearly_counts["year"], yearly_counts["count"],
           color="#1a73e8", alpha=0.85, width=0.8)

    # Annotate the growth
    first_year = yearly_counts.iloc[0]
    peak_year = yearly_counts.loc[yearly_counts["count"].idxmax()]
    growth = peak_year["count"] / first_year["count"] if first_year["count"] > 0 else 0

    ax.annotate(
        f'{first_year["count"]:,.0f} events',
        xy=(first_year["year"], first_year["count"]),
        xytext=(first_year["year"] + 3, peak_year["count"] * 0.3),
        fontsize=10, color="#666",
        arrowprops=dict(arrowstyle="->", color="#999"),
    )
    ax.annotate(
        f'{peak_year["count"]:,.0f} events\n({growth:,.0f}x growth)',
        xy=(peak_year["year"], peak_year["count"]),
        xytext=(peak_year["year"] - 6, peak_year["count"] * 1.05),
        fontsize=10, fontweight="bold", color="#d93025",
        arrowprops=dict(arrowstyle="->", color="#d93025"),
    )

    ax.set_title("Flash Flood Events Detected Per Year\n— or is it news coverage?",
                 fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Events Detected", fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    ax.text(0.02, 0.95,
            "Source: Google Groundsource dataset (2.6M events from news articles, 2000–2026)",
            transform=ax.transAxes, fontsize=8, color="#999", va="top")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


def plot_bias_normalized(yearly_counts: pd.DataFrame, save_path: str = None) -> plt.Figure:
    """Chart 2: Overlay event growth vs estimated digital news growth.

    Uses a simple exponential proxy for global digital news volume.
    Internet users: ~400M (2000) → ~5.5B (2025) ≈ 13.75x
    Online news output grew even faster due to digital-native outlets.
    We use a conservative 15-20x estimate for indexed news articles.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    years = yearly_counts["year"].values
    counts = yearly_counts["count"].values

    # Normalize both to year 2007 (when dataset has enough events to be meaningful)
    ref_idx = np.where(years == 2007)[0]
    if len(ref_idx) == 0:
        ref_idx = [7]  # fallback
    ref_idx = ref_idx[0]

    norm_events = counts / counts[ref_idx]

    # Conservative proxy: internet users grew ~14x from 2000 to 2025
    # Online news articles grew faster. Use a simple logistic-like growth curve.
    internet_users_billions = {
        2000: 0.41, 2001: 0.50, 2002: 0.63, 2003: 0.72, 2004: 0.82,
        2005: 1.02, 2006: 1.15, 2007: 1.37, 2008: 1.57, 2009: 1.77,
        2010: 2.02, 2011: 2.23, 2012: 2.49, 2013: 2.73, 2014: 2.96,
        2015: 3.19, 2016: 3.42, 2017: 3.65, 2018: 3.90, 2019: 4.13,
        2020: 4.59, 2021: 4.90, 2022: 5.16, 2023: 5.35, 2024: 5.52,
        2025: 5.56, 2026: 5.60,
    }
    news_proxy = np.array([internet_users_billions.get(y, 5.6) for y in years])
    norm_news = news_proxy / news_proxy[ref_idx]

    ax.plot(years, norm_events, "o-", color="#d93025", linewidth=2.5,
            markersize=5, label="Detected flood events", zorder=3)
    ax.plot(years, norm_news, "s--", color="#1a73e8", linewidth=2,
            markersize=4, label="Internet users (proxy for digital news)", zorder=2)

    ax.fill_between(years, norm_events, norm_news,
                    where=(norm_events > norm_news),
                    alpha=0.1, color="#d93025")

    ax.set_title("Are Floods Increasing — or Is News Coverage?\nBoth curves normalized to 2007 = 1.0",
                 fontsize=15, fontweight="bold", pad=15)
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Growth relative to 2007", fontsize=12)
    ax.legend(fontsize=11, loc="upper left")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}x"))

    ax.text(0.02, 0.02,
            "Event detection grows faster than internet adoption — likely because\n"
            "news digitization (articles going online) grew faster than raw user count.",
            transform=ax.transAxes, fontsize=9, color="#666", va="bottom",
            style="italic")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


def plot_country_growth(growth_df: pd.DataFrame, n: int = 20,
                        save_path: str = None) -> plt.Figure:
    """Chart 3: Countries with highest growth factor — what might be real.

    growth_df: from trends.country_growth_ranking()
    """
    _apply_style()
    top = growth_df.head(n).copy()
    top = top.sort_values("growth_factor", ascending=True)  # horizontal bar, ascending

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ["#d93025" if g > 50 else "#ea8600" if g > 20 else "#1a73e8"
              for g in top["growth_factor"]]

    ax.barh(top["country"], top["growth_factor"], color=colors, alpha=0.85)

    for i, (_, row) in enumerate(top.iterrows()):
        ax.text(row["growth_factor"] + 0.5, i,
                f'{row["growth_factor"]:.0f}x',
                va="center", fontsize=9, fontweight="bold")

    ax.set_title("Which Countries Show the Fastest Growth in Detected Flood Events?\n"
                 "Growth factor: avg events/year (2018–2025) vs (2005–2012)",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Growth Factor (higher = faster acceleration)", fontsize=11)

    ax.text(0.98, 0.02,
            "⚠ High growth may reflect news digitization, not actual flood increase.\n"
            "Countries with low baseline coverage will show inflated growth.",
            transform=ax.transAxes, fontsize=8, color="#999",
            ha="right", va="bottom", style="italic")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


def plot_top_countries(country_counts: pd.DataFrame, n: int = 20,
                       save_path: str = None) -> plt.Figure:
    """Chart 4: Top N countries by total event count — the LinkedIn chart."""
    _apply_style()
    top = country_counts.head(n).copy()
    top = top.sort_values("count", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(top["country"], top["count"], color="#1a73e8", alpha=0.85)

    for i, (_, row) in enumerate(top.iterrows()):
        ax.text(row["count"] + 500, i,
                f'{row["count"]:,.0f}',
                va="center", fontsize=9)

    ax.set_title("Top 20 Countries by Total Flash Flood Events Detected (2000–2026)",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Total Events Detected", fontsize=11)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    ax.text(0.98, 0.02,
            "Source: Google Groundsource — 2.6M events extracted by Gemini from news articles",
            transform=ax.transAxes, fontsize=8, color="#999", ha="right", va="bottom")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig
