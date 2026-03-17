"""Tests for the groundsource package.

These tests use the cached enriched dataset. Run after FloodDB() has been
called at least once to build the cache.
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from groundsource.db import FloodDB, _CITY_COORDS, _COUNTRY_ALIASES
from groundsource.spatial import haversine_km, search_by_bbox
from groundsource.trends import yearly_counts, growth_rate, country_growth_ranking


@pytest.fixture(scope="module")
def db():
    """Load FloodDB once for all tests."""
    return FloodDB()


# ── Basic loading ───────────────────────────────────────────────────────

class TestLoading:
    def test_loads_data(self, db):
        assert len(db) > 2_000_000

    def test_repr(self, db):
        r = repr(db)
        assert "FloodDB" in r
        assert "events" in r
        assert "countries" in r

    def test_info_keys(self, db):
        info = db.info()
        assert "total_events" in info
        assert "date_range" in info
        assert "countries" in info
        assert "continents" in info
        assert info["total_events"] == len(db)

    def test_to_dataframe(self, db):
        df = db.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(db)
        # Ensure it's a copy, not a reference
        assert df is not db.df

    def test_enriched_columns(self, db):
        expected = {"uuid", "area_km2", "start_date", "end_date",
                    "centroid_lon", "centroid_lat", "country", "iso_a3",
                    "continent", "year"}
        assert expected == set(db.df.columns)


# ── Country search ──────────────────────────────────────────────────────

class TestCountrySearch:
    def test_exact_name(self, db):
        result = db.search(country="India")
        assert len(result) > 100_000
        assert (result["country"] == "India").all()

    def test_case_insensitive(self, db):
        r1 = db.search(country="India")
        r2 = db.search(country="india")
        assert len(r1) == len(r2)

    def test_alias_usa(self, db):
        r1 = db.search(country="USA")
        r2 = db.search(country="United States of America")
        assert len(r1) == len(r2)
        assert len(r1) > 100_000

    def test_alias_uk(self, db):
        result = db.search(country="UK")
        assert len(result) > 10_000
        assert (result["country"] == "United Kingdom").all()

    def test_nonexistent_country(self, db):
        result = db.search(country="Atlantis")
        assert len(result) == 0


# ── Continent search ────────────────────────────────────────────────────

class TestContinentSearch:
    def test_continent_filter(self, db):
        result = db.search(continent="Africa")
        assert len(result) > 10_000
        assert (result["continent"] == "Africa").all()

    def test_case_insensitive(self, db):
        r1 = db.search(continent="Asia")
        r2 = db.search(continent="asia")
        assert len(r1) == len(r2)


# ── City search ─────────────────────────────────────────────────────────

class TestCitySearch:
    def test_houston(self, db):
        result = db.search(city="Houston", radius_km=100)
        assert len(result) > 1000

    def test_mumbai(self, db):
        result = db.search(city="Mumbai", radius_km=50)
        assert len(result) > 500

    def test_case_insensitive_city(self, db):
        r1 = db.search(city="houston")
        r2 = db.search(city="Houston")
        assert len(r1) == len(r2)

    def test_unknown_city_raises(self, db):
        with pytest.raises(ValueError, match="not in built-in gazetteer"):
            db.search(city="Timbuktu")

    def test_jakarta_not_negative_lon(self):
        lon, lat = _CITY_COORDS["jakarta"]
        assert lon > 0, "Jakarta longitude should be positive (East)"


# ── Year range ──────────────────────────────────────────────────────────

class TestYearRange:
    def test_year_range(self, db):
        result = db.search(year_range=(2020, 2020))
        assert (result["year"] == 2020).all()
        assert len(result) > 50_000

    def test_year_range_with_country(self, db):
        result = db.search(country="India", year_range=(2024, 2024))
        assert (result["year"] == 2024).all()
        assert (result["country"] == "India").all()


# ── Bbox search ─────────────────────────────────────────────────────────

class TestBboxSearch:
    def test_bbox(self, db):
        # Southeast Asia
        result = db.search(bbox=[0, 95, 25, 120])
        assert len(result) > 10_000
        assert result["centroid_lat"].min() >= 0
        assert result["centroid_lon"].min() >= 95


# ── Combined filters ────────────────────────────────────────────────────

class TestCombinedFilters:
    def test_country_plus_year(self, db):
        result = db.search(country="USA", year_range=(2020, 2022))
        assert len(result) > 0
        assert (result["year"] >= 2020).all()
        assert (result["year"] <= 2022).all()

    def test_continent_plus_city(self, db):
        # City in Asia
        result = db.search(continent="Asia", city="Mumbai")
        assert len(result) > 0


# ── Trend analysis ──────────────────────────────────────────────────────

class TestTrends:
    def test_trend_global(self, db):
        t = db.trend()
        assert "year" in t.columns
        assert "count" in t.columns
        assert len(t) > 20  # at least 20 years

    def test_trend_country(self, db):
        t = db.trend(country="India")
        assert len(t) > 10

    def test_trend_alias(self, db):
        t1 = db.trend(country="USA")
        t2 = db.trend(country="United States of America")
        assert t1["count"].sum() == t2["count"].sum()

    def test_growth(self, db):
        g = db.growth(country="India")
        assert isinstance(g["growth_factor"], float)
        assert g["growth_factor"] > 1  # India definitely grew
        assert isinstance(g["early_avg"], float)

    def test_compare(self, db):
        comp = db.compare(["USA", "UK", "India"])
        assert "United States of America" in comp.columns
        assert "United Kingdom" in comp.columns
        assert "India" in comp.columns
        assert len(comp) > 20

    def test_top_countries(self, db):
        top = db.top_countries(10)
        assert len(top) == 10
        assert top.iloc[0]["count"] > top.iloc[-1]["count"]

    def test_country_growth_ranking(self, db):
        ranking = db.country_growth_ranking(10)
        assert len(ranking) == 10
        assert "growth_factor" in ranking.columns

    def test_bias_check(self, db):
        bias = db.bias_check()
        assert "year" in bias.columns
        assert "count" in bias.columns
        assert "cumulative_growth" in bias.columns
        # 2024 should have way more events than 2000
        y2000 = bias[bias["year"] == 2000]["count"].iloc[0]
        y2024 = bias[bias["year"] == 2024]["count"].iloc[0]
        assert y2024 > y2000 * 100


# ── Spatial utilities ───────────────────────────────────────────────────

class TestSpatialUtils:
    def test_haversine_known_distance(self):
        # London to Paris ≈ 344 km
        dist = haversine_km(-0.13, 51.51, 2.35, 48.86)
        assert 340 < dist < 350

    def test_haversine_same_point(self):
        dist = haversine_km(0, 0, 0, 0)
        assert dist == 0


# ── Discovery helpers ───────────────────────────────────────────────────

class TestDiscovery:
    def test_available_cities(self, db):
        cities = db.available_cities()
        assert "houston" in cities
        assert "mumbai" in cities
        assert len(cities) > 90

    def test_available_countries(self, db):
        countries = db.available_countries()
        assert "India" in countries
        assert len(countries) > 150


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
