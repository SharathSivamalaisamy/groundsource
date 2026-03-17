"""FloodDB — Main interface to the Groundsource flash flood dataset."""

import pandas as pd
import numpy as np

from groundsource.cache import (
    download_parquet,
    get_enriched_parquet_path,
    load_from_local,
)
from groundsource.spatial import enrich_dataframe, search_by_radius, search_by_bbox
from groundsource import trends as _trends
from groundsource import charts as _charts

# Common country name aliases -> Natural Earth canonical name
_COUNTRY_ALIASES = {
    "usa": "United States of America",
    "us": "United States of America",
    "united states": "United States of America",
    "america": "United States of America",
    "uk": "United Kingdom",
    "britain": "United Kingdom",
    "great britain": "United Kingdom",
    "england": "United Kingdom",
    "uae": "United Arab Emirates",
    "south korea": "South Korea",
    "korea": "South Korea",
    "north korea": "North Korea",
    "dr congo": "Dem. Rep. Congo",
    "democratic republic of congo": "Dem. Rep. Congo",
    "drc": "Dem. Rep. Congo",
    "congo": "Dem. Rep. Congo",
    "ivory coast": "Ivory Coast",
    "cote d'ivoire": "Ivory Coast",
    "czech republic": "Czechia",
    "czechia": "Czechia",
    "bosnia": "Bosnia and Herz.",
    "dominican republic": "Dominican Rep.",
    "central african republic": "Central African Rep.",
}

# Simple built-in city geocoding (major cities only, no external API needed)
# Format: city_name -> (lon, lat)
_CITY_COORDS = {
    "houston": (-95.37, 29.76), "mumbai": (72.88, 19.08),
    "jakarta": (106.85, -6.21), "lagos": (3.39, 6.52),
    "dhaka": (90.41, 23.81), "bangkok": (100.50, 13.76),
    "manila": (120.98, 14.60), "kolkata": (88.36, 22.57),
    "chennai": (80.27, 13.08), "delhi": (77.21, 28.61),
    "new york": (-74.01, 40.71), "los angeles": (-118.24, 34.05),
    "chicago": (-87.63, 41.88), "miami": (-80.19, 25.76),
    "london": (-0.13, 51.51), "paris": (2.35, 48.86),
    "berlin": (13.40, 52.52), "rome": (12.50, 41.90),
    "madrid": (-3.70, 40.42), "tokyo": (139.69, 35.69),
    "beijing": (116.41, 39.90), "shanghai": (121.47, 31.23),
    "sydney": (151.21, -33.87), "melbourne": (144.96, -37.81),
    "sao paulo": (-46.63, -23.55), "rio de janeiro": (-43.17, -22.91),
    "buenos aires": (-58.38, -34.60), "mexico city": (-99.13, 19.43),
    "cairo": (31.24, 30.04), "nairobi": (36.82, -1.29),
    "johannesburg": (28.05, -26.20), "cape town": (18.42, -33.93),
    "istanbul": (28.98, 41.01), "moscow": (37.62, 55.76),
    "dubai": (55.30, 25.20), "singapore": (103.85, 1.29),
    "kuala lumpur": (101.69, 3.14), "hanoi": (105.85, 21.03),
    "ho chi minh city": (106.63, 10.82), "seoul": (126.98, 37.57),
    "osaka": (135.50, 34.69), "lima": (-77.04, -12.05),
    "bogota": (-74.07, 4.71), "santiago": (-70.65, -33.45),
    "accra": (-0.19, 5.56), "kinshasa": (15.31, -4.32),
    "addis ababa": (38.75, 9.02), "dar es salaam": (39.27, -6.79),
    "karachi": (67.01, 24.86), "lahore": (74.35, 31.56),
    "islamabad": (73.05, 33.69), "kabul": (69.17, 34.53),
    "kathmandu": (85.32, 27.72), "colombo": (79.86, 6.93),
    "yangon": (96.15, 16.87), "phnom penh": (104.92, 11.56),
    "taipei": (121.57, 25.03), "hong kong": (114.17, 22.32),
    "amsterdam": (4.90, 52.37), "brussels": (4.35, 50.85),
    "vienna": (16.37, 48.21), "zurich": (8.54, 47.38),
    "munich": (11.58, 48.14), "milan": (9.19, 45.46),
    "barcelona": (2.17, 41.39), "lisbon": (-9.14, 38.74),
    "athens": (23.73, 37.98), "bucharest": (26.10, 44.43),
    "warsaw": (21.01, 52.23), "prague": (14.42, 50.08),
    "budapest": (19.04, 47.50), "stockholm": (18.07, 59.33),
    "oslo": (10.75, 59.91), "copenhagen": (12.57, 55.68),
    "helsinki": (24.94, 60.17), "dublin": (-6.26, 53.35),
    "toronto": (-79.38, 43.65), "vancouver": (-123.12, 49.28),
    "montreal": (-73.57, 45.50), "abuja": (7.49, 9.06),
    "new orleans": (-90.07, 29.95), "denver": (-104.99, 39.74),
    "atlanta": (-84.39, 33.75), "dallas": (-96.80, 32.78),
    "seattle": (-122.33, 47.61), "san francisco": (-122.42, 37.77),
    "phoenix": (-112.07, 33.45), "las vegas": (-115.14, 36.17),
    "washington": (-77.04, 38.91), "boston": (-71.06, 42.36),
    "philadelphia": (-75.17, 39.95), "detroit": (-83.05, 42.33),
    "minneapolis": (-93.27, 44.98), "portland": (-122.68, 45.52),
    "pittsburgh": (-79.99, 40.44), "st louis": (-90.20, 38.63),
    "nashville": (-86.78, 36.16), "charlotte": (-80.84, 35.23),
}


def _resolve_country(name: str, df: pd.DataFrame) -> pd.Series:
    """Resolve a country name to a boolean mask, handling aliases and fuzzy matching."""
    lower = name.lower()

    # Check aliases first
    if lower in _COUNTRY_ALIASES:
        canonical = _COUNTRY_ALIASES[lower]
        return df["country"] == canonical

    # Exact case-insensitive match
    mask = df["country"].str.lower() == lower
    if mask.sum() > 0:
        return mask

    # Substring match as fallback
    return df["country"].str.contains(name, case=False, na=False)


class FloodDB:
    """Interface to Google's Groundsource flash flood dataset (2.6M events, 2000–2026).

    Usage:
        from groundsource import FloodDB
        db = FloodDB()  # auto-downloads from Zenodo if not cached
        floods = db.search(country="India")
        trend = db.trend("India")
    """

    def __init__(self, local_path: str = None):
        """Load the Groundsource dataset.

        Args:
            local_path: Path to a local copy of groundsource_2026.parquet.
                        If None, downloads from Zenodo and caches automatically.
        """
        enriched_path = get_enriched_parquet_path()

        if enriched_path.exists():
            print(f"Loading enriched dataset from cache...")
            self._df = pd.read_parquet(enriched_path)
            print(f"  Loaded {len(self._df):,} events.")
        else:
            # Load raw parquet
            if local_path:
                raw_path = load_from_local(local_path)
            else:
                raw_path = download_parquet()

            print("Loading raw dataset...")
            raw_df = pd.read_parquet(raw_path)
            print(f"  Loaded {len(raw_df):,} raw events.")

            # Enrich with spatial data
            print("Enriching with country/continent data (one-time, ~2 min)...")
            self._df = enrich_dataframe(raw_df)

            # Cache enriched version
            print(f"  Caching enriched dataset to {enriched_path}...")
            self._df.to_parquet(enriched_path, index=False)
            print("  Cached. Future loads will be instant.")

    @property
    def df(self) -> pd.DataFrame:
        """Access the full enriched DataFrame."""
        return self._df

    def __len__(self) -> int:
        return len(self._df)

    def __repr__(self) -> str:
        years = f"{self._df['year'].min()}–{self._df['year'].max()}"
        countries = self._df["country"].nunique()
        return f"FloodDB({len(self._df):,} events, {years}, {countries} countries)"

    def info(self) -> dict:
        """Summary statistics about the dataset."""
        df = self._df
        return {
            "total_events": len(df),
            "date_range": (df["start_date"].min(), df["start_date"].max()),
            "countries": df["country"].nunique(),
            "continents": sorted(df["continent"].dropna().unique().tolist()),
            "untagged_events": int(df["country"].isna().sum()),
            "columns": list(df.columns),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Return the full enriched dataset as a pandas DataFrame."""
        return self._df.copy()

    @staticmethod
    def available_cities() -> list:
        """List all city names available for city search."""
        return sorted(_CITY_COORDS.keys())

    def available_countries(self) -> list:
        """List all country names in the dataset."""
        return sorted(self._df["country"].dropna().unique().tolist())

    # ── Search ──────────────────────────────────────────────────────────

    def search(self, country: str = None, continent: str = None,
               city: str = None, radius_km: float = 100,
               bbox: list = None,
               year_range: tuple = None) -> pd.DataFrame:
        """Search for flood events by location and/or time.

        Args:
            country: Country name (e.g., "India", "United States of America")
            continent: Continent name (e.g., "Asia", "Africa")
            city: City name for radius search (e.g., "Houston")
            radius_km: Radius in km for city search (default 100)
            bbox: Bounding box [min_lat, min_lon, max_lat, max_lon]
            year_range: Tuple of (start_year, end_year) inclusive

        Returns:
            Filtered DataFrame of matching events.
        """
        result = self._df

        if year_range:
            result = result[(result["year"] >= year_range[0]) & (result["year"] <= year_range[1])]

        if continent:
            result = result[result["continent"].str.lower().fillna("") == continent.lower()]

        if country:
            mask = _resolve_country(country, result)
            result = result[mask]

        if city:
            city_lower = city.lower()
            if city_lower in _CITY_COORDS:
                lon, lat = _CITY_COORDS[city_lower]
                result = search_by_radius(result, lon, lat, radius_km)
            else:
                raise ValueError(
                    f"City '{city}' not in built-in gazetteer. "
                    f"Use bbox=[min_lat, min_lon, max_lat, max_lon] or "
                    f"search(country=...) instead. "
                    f"Available cities: {len(_CITY_COORDS)}"
                )

        if bbox:
            result = search_by_bbox(result, bbox)

        return result.copy()

    # ── Trend Analysis ──────────────────────────────────────────────────

    def trend(self, country: str = None, continent: str = None) -> pd.DataFrame:
        """Yearly event counts, optionally filtered by country/continent.

        Returns DataFrame with columns: year, count
        """
        df = self._df
        if country:
            df = df[_resolve_country(country, df)]
        if continent:
            df = df[df["continent"].str.lower().fillna("") == continent.lower()]
        return _trends.yearly_counts(df)

    def growth(self, country: str = None, continent: str = None,
               early: tuple = (2005, 2012), recent: tuple = (2018, 2025)) -> dict:
        """Compare average yearly events between two periods."""
        counts = self.trend(country=country, continent=continent)
        return _trends.growth_rate(counts, early=early, recent=recent)

    def compare(self, countries: list) -> pd.DataFrame:
        """Side-by-side yearly counts for multiple countries.

        Accepts aliases (e.g., "USA", "UK") and case-insensitive names.
        """
        # Resolve each country name to its canonical form
        resolved = []
        for c in countries:
            lower = c.lower()
            if lower in _COUNTRY_ALIASES:
                resolved.append(_COUNTRY_ALIASES[lower])
            else:
                # Find best match in dataset
                mask = self._df["country"].str.lower() == lower
                if mask.sum() > 0:
                    resolved.append(self._df.loc[mask, "country"].iloc[0])
                else:
                    resolved.append(c)  # pass through, will show zeros
        return _trends.compare_countries(self._df, resolved)

    def top_countries(self, n: int = 20) -> pd.DataFrame:
        """Top N countries by total event count."""
        return _trends.top_countries(self._df, n=n)

    def country_growth_ranking(self, n: int = 20, **kwargs) -> pd.DataFrame:
        """Rank countries by flood event growth rate."""
        return _trends.country_growth_ranking(self._df, n=n, **kwargs)

    def bias_check(self) -> pd.DataFrame:
        """Global yearly event counts for bias analysis.

        Returns the hockey-stick curve that should be compared against
        digital news growth. If the curves track together, the dataset's
        growth reflects news digitization, not increasing floods.
        """
        return _trends.bias_check(self._df)

    # ── Charts ──────────────────────────────────────────────────────────

    def plot_hockey_stick(self, save_path: str = None):
        """Chart 1: The 807x hockey stick — events per year."""
        data = self.bias_check()
        return _charts.plot_hockey_stick(data, save_path=save_path)

    def plot_bias(self, save_path: str = None):
        """Chart 2: Event growth vs internet/news growth."""
        data = self.bias_check()
        return _charts.plot_bias_normalized(data, save_path=save_path)

    def plot_country_growth(self, n: int = 20, save_path: str = None, **kwargs):
        """Chart 3: Countries with fastest flood event growth."""
        data = self.country_growth_ranking(n=n, **kwargs)
        return _charts.plot_country_growth(data, n=n, save_path=save_path)

    def plot_top_countries(self, n: int = 20, save_path: str = None):
        """Chart 4: Top N countries by total events — the LinkedIn chart."""
        data = self.top_countries(n=n)
        return _charts.plot_top_countries(data, n=n, save_path=save_path)
