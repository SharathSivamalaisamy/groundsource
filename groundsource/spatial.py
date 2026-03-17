"""Spatial operations: WKB decoding, country tagging, geocoding, search."""

from pathlib import Path
from math import radians, cos, sin, asin, sqrt

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import wkb
from shapely.geometry import Point


# Path to bundled Natural Earth shapefile
_DATA_DIR = Path(__file__).parent / "data"
_NE_SHP = _DATA_DIR / "ne_110m_admin_0_countries.shp"


def decode_centroids(geometry_series: pd.Series) -> pd.DataFrame:
    """Decode WKB geometry bytes to centroid lon/lat columns.

    Returns DataFrame with columns: centroid_lon, centroid_lat
    """
    lons = np.empty(len(geometry_series), dtype=np.float64)
    lats = np.empty(len(geometry_series), dtype=np.float64)

    for i, geom_bytes in enumerate(geometry_series):
        geom = wkb.loads(geom_bytes)
        c = geom.centroid
        lons[i] = c.x
        lats[i] = c.y

    return pd.DataFrame({"centroid_lon": lons, "centroid_lat": lats})


def tag_countries(lons: np.ndarray, lats: np.ndarray) -> pd.DataFrame:
    """Spatial join centroids against Natural Earth to get country/continent.

    Returns DataFrame with columns: country, iso_a3, continent
    """
    if not _NE_SHP.exists():
        raise FileNotFoundError(
            f"Natural Earth shapefile not found at {_NE_SHP}. "
            "Please reinstall the groundsource package."
        )

    world = gpd.read_file(_NE_SHP)[["NAME", "ISO_A3", "CONTINENT", "geometry"]]

    points = gpd.GeoDataFrame(
        {"idx": np.arange(len(lons))},
        geometry=gpd.points_from_xy(lons, lats),
        crs="EPSG:4326",
    )

    joined = gpd.sjoin(points, world, how="left", predicate="within")

    # Handle duplicates from sjoin (point on border matched to multiple countries)
    joined = joined.drop_duplicates(subset="idx", keep="first")
    joined = joined.sort_values("idx").reset_index(drop=True)

    return pd.DataFrame({
        "country": joined["NAME"].values,
        "iso_a3": joined["ISO_A3"].values,
        "continent": joined["CONTINENT"].values,
    })


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add centroid_lon, centroid_lat, country, iso_a3, continent to DataFrame."""
    print("  Decoding WKB geometries (2.6M polygons)...")
    centroids = decode_centroids(df["geometry"])

    print("  Tagging countries via spatial join...")
    countries = tag_countries(centroids["centroid_lon"].values, centroids["centroid_lat"].values)

    result = df.copy()
    result["centroid_lon"] = centroids["centroid_lon"].values
    result["centroid_lat"] = centroids["centroid_lat"].values
    result["country"] = countries["country"].values
    result["iso_a3"] = countries["iso_a3"].values
    result["continent"] = countries["continent"].values

    # Parse dates
    result["start_date"] = pd.to_datetime(result["start_date"])
    result["end_date"] = pd.to_datetime(result["end_date"])
    result["year"] = result["start_date"].dt.year

    # Drop raw geometry bytes (no longer needed after enrichment)
    result = result.drop(columns=["geometry"])

    untagged = result["country"].isna().sum()
    pct = untagged / len(result) * 100
    print(f"  Enrichment complete. {untagged:,} events ({pct:.1f}%) "
          f"fell outside country boundaries (ocean/border).")

    return result


def haversine_km(lon1, lat1, lon2, lat2):
    """Haversine distance in km between two points."""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371 * 2 * asin(sqrt(a))


def search_by_radius(df: pd.DataFrame, lon: float, lat: float, radius_km: float) -> pd.DataFrame:
    """Filter events within radius_km of a point using vectorized haversine."""
    lon1 = np.radians(df["centroid_lon"].values)
    lat1 = np.radians(df["centroid_lat"].values)
    lon2 = radians(lon)
    lat2 = radians(lat)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist_km = 6371 * 2 * np.arcsin(np.sqrt(a))

    return df[dist_km <= radius_km].copy()


def search_by_bbox(df: pd.DataFrame, bbox: list) -> pd.DataFrame:
    """Filter events within bounding box [min_lat, min_lon, max_lat, max_lon]."""
    min_lat, min_lon, max_lat, max_lon = bbox
    mask = (
        (df["centroid_lat"] >= min_lat)
        & (df["centroid_lat"] <= max_lat)
        & (df["centroid_lon"] >= min_lon)
        & (df["centroid_lon"] <= max_lon)
    )
    return df[mask].copy()
