"""Trend analysis and bias detection for flood event data."""

import pandas as pd
import numpy as np


def yearly_counts(df: pd.DataFrame, group_col: str = None, group_val: str = None) -> pd.DataFrame:
    """Count events per year, optionally filtered by a group column.

    Returns DataFrame with columns: year, count
    """
    subset = df
    if group_col and group_val:
        subset = df[df[group_col] == group_val]

    counts = subset.groupby("year").size().reset_index(name="count")
    return counts


def growth_rate(counts: pd.DataFrame, early=(2000, 2012), recent=(2015, 2025)) -> dict:
    """Compare average yearly counts between two periods.

    Returns dict with early_avg, recent_avg, growth_factor.
    """
    early_avg = counts[(counts["year"] >= early[0]) & (counts["year"] <= early[1])]["count"].mean()
    recent_avg = counts[(counts["year"] >= recent[0]) & (counts["year"] <= recent[1])]["count"].mean()

    if early_avg == 0 or pd.isna(early_avg):
        factor = float("inf") if recent_avg > 0 else 0
    else:
        factor = recent_avg / early_avg

    return {
        "early_period": early,
        "recent_period": recent,
        "early_avg": float(round(early_avg, 1)) if not pd.isna(early_avg) else 0.0,
        "recent_avg": float(round(recent_avg, 1)) if not pd.isna(recent_avg) else 0.0,
        "growth_factor": float(round(factor, 1)),
    }


def top_countries(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Top N countries by total event count."""
    counts = df.groupby("country").size().reset_index(name="count")
    return counts.sort_values("count", ascending=False).head(n).reset_index(drop=True)


def country_growth_ranking(df: pd.DataFrame, n: int = 20,
                           early=(2005, 2012), recent=(2018, 2025),
                           min_early_events: int = 10) -> pd.DataFrame:
    """Rank countries by flood event growth rate between two periods.

    Filters to countries with at least min_early_events in the early period
    to avoid divide-by-zero / noise from tiny samples.
    """
    early_counts = (
        df[(df["year"] >= early[0]) & (df["year"] <= early[1])]
        .groupby("country").size().reset_index(name="early_count")
    )
    recent_counts = (
        df[(df["year"] >= recent[0]) & (df["year"] <= recent[1])]
        .groupby("country").size().reset_index(name="recent_count")
    )

    merged = early_counts.merge(recent_counts, on="country", how="inner")
    merged = merged[merged["early_count"] >= min_early_events]

    early_years = early[1] - early[0] + 1
    recent_years = recent[1] - recent[0] + 1
    merged["early_avg"] = merged["early_count"] / early_years
    merged["recent_avg"] = merged["recent_count"] / recent_years
    merged["growth_factor"] = merged["recent_avg"] / merged["early_avg"]

    return merged.sort_values("growth_factor", ascending=False).head(n).reset_index(drop=True)


def bias_check(df: pd.DataFrame) -> pd.DataFrame:
    """Return global yearly event counts for bias analysis.

    The returned DataFrame has columns: year, count.
    Users should plot this and compare against digital news growth curves.
    A hockey-stick shape matching internet/news growth indicates
    reporting bias, not necessarily increasing flood frequency.
    """
    counts = df.groupby("year").size().reset_index(name="count")

    # Add some context columns
    base_year = counts.loc[counts["year"].idxmin(), "count"]
    counts["cumulative_growth"] = counts["count"] / base_year if base_year > 0 else 0

    return counts


def compare_countries(df: pd.DataFrame, countries: list) -> pd.DataFrame:
    """Side-by-side yearly counts for multiple countries.

    Returns DataFrame with columns: year, country1, country2, ...
    """
    result = None
    for country in countries:
        counts = yearly_counts(df, group_col="country", group_val=country)
        counts = counts.rename(columns={"count": country})
        if result is None:
            result = counts
        else:
            result = result.merge(counts, on="year", how="outer")

    if result is not None:
        result = result.sort_values("year").fillna(0)
        for col in countries:
            result[col] = result[col].astype(int)

    return result
