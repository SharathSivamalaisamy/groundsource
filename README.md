# groundsource

**The first Python package for Google's Groundsource flash flood dataset.**

Google used Gemini to extract 2.6 million flash flood events from 20+ years of news articles across 150+ countries. They released the raw data as a single 667MB Parquet file with undocumented WKB polygon geometries. No city names. No country names. No documentation.

This package makes it usable.

```python
from groundsource import FloodDB

db = FloodDB()  # auto-downloads + enriches on first run
floods = db.search(country="India", year_range=(2020, 2025))
print(f"{len(floods):,} flood events in India (2020-2025)")
```
```
360,293 flood events in India (2020-2025)
```

## The 807x Problem

Before using this data to claim "floods are increasing," look at this:

![Hockey Stick](charts/01_hockey_stick.png)

The dataset detected **498 events in 2000** and **402,012 in 2024** — an 807x increase. Did flash floods really increase 807-fold in 24 years?

No. Digital news did.

![Bias Analysis](charts/02_bias_normalized.png)

Groundsource extracts flood events from **news articles**. In 2000, most news wasn't online. By 2024, virtually all news is digital and indexable. The hockey stick tracks news digitization, not flood frequency. Any analysis using this dataset must account for this reporting bias.

## What the data actually shows

Once you understand the bias, you can still extract signal. Countries where event growth **exceeds** the global news digitization curve may genuinely be experiencing more floods. Countries tracking below it might be stable.

![Country Growth](charts/03_country_growth.png)

The top 5 countries by total detected events:

![Top Countries](charts/04_top_countries.png)

| Country | Events | Share |
|---------|--------|-------|
| India | 360,293 | 13.6% |
| Indonesia | 305,573 | 11.5% |
| USA | 228,989 | 8.7% |
| Brazil | 152,440 | 5.8% |
| Mexico | 128,433 | 4.9% |

## Installation

```bash
pip install groundsource
```

**Dependencies:** pandas, pyarrow, geopandas, shapely, matplotlib

**First run:** Downloads 667MB from Zenodo, decodes 2.6M WKB polygons, spatial-joins against Natural Earth boundaries to tag every event with country/continent. Takes ~2-3 minutes. Cached after that — subsequent loads take <1 second.

## Quick Start

### Search by country, city, or region

```python
from groundsource import FloodDB
db = FloodDB()

# By country (supports aliases: "USA", "UK", etc.)
india = db.search(country="India")
usa = db.search(country="USA")

# By city (100km radius by default, 98 major cities built-in)
houston = db.search(city="Houston", radius_km=50)
mumbai = db.search(city="Mumbai", year_range=(2020, 2025))

# By continent
asia = db.search(continent="Asia")

# By bounding box [min_lat, min_lon, max_lat, max_lon]
southeast_asia = db.search(bbox=[0, 95, 25, 120])

# Combine filters
recent_india = db.search(country="India", year_range=(2020, 2025))
```

### Trend analysis

```python
# Yearly event counts for a country
trend = db.trend(country="India")
# Returns: DataFrame with columns [year, count]

# Growth rate between two periods
growth = db.growth(country="India")
# Returns: {'early_avg': 682.4, 'recent_avg': 38592.6, 'growth_factor': 56.6, ...}

# Compare countries side by side
comparison = db.compare(["USA", "UK", "India", "Indonesia"])
# Returns: DataFrame with year rows and country columns

# Top countries by total events
top = db.top_countries(20)

# Country ranking by growth acceleration
ranking = db.country_growth_ranking(20)
```

### Bias detection

```python
# The most important analysis you can do with this dataset
bias = db.bias_check()
# Returns yearly event counts — plot against digital news growth to see the bias
```

### Built-in charts

```python
db.plot_hockey_stick(save_path="hockey_stick.png")
db.plot_bias(save_path="bias.png")
db.plot_top_countries(save_path="top_countries.png")
db.plot_country_growth(save_path="growth.png")
```

### Access the raw DataFrame

```python
df = db.to_dataframe()
# Columns: uuid, area_km2, start_date, end_date,
#           centroid_lon, centroid_lat, country, iso_a3,
#           continent, year
```

## What this package does for you

The raw dataset from Zenodo is a 667MB Parquet file with 5 columns:

| Raw Column | Type | Problem |
|-----------|------|---------|
| `uuid` | string | Just an ID |
| `area_km2` | float | Fine as-is |
| `geometry` | WKB binary | **Opaque binary blobs** — need `shapely` to decode |
| `start_date` | string | Not datetime |
| `end_date` | string | Not datetime |

No city names. No country names. No continent. No documentation. To answer "how many floods happened in India?" you need to decode 2.6M WKB polygons, compute centroids, download country boundary shapefiles, and run a spatial join.

This package does all of that once and caches the result:

| Enriched Column | Type | Source |
|----------------|------|--------|
| `centroid_lon` | float | Decoded from WKB |
| `centroid_lat` | float | Decoded from WKB |
| `country` | string | Spatial join vs Natural Earth |
| `iso_a3` | string | ISO country code |
| `continent` | string | From Natural Earth |
| `year` | int | Extracted from start_date |

## Dataset Details

- **Source:** [Google Groundsource](https://research.google/blog/introducing-groundsource-turning-news-reports-into-data-with-gemini/) — Gemini parsed ~5M news articles
- **File:** [groundsource_2026.parquet on Zenodo](https://zenodo.org/records/18647054) (CC BY 4.0)
- **Records:** 2,646,302 flood events
- **Coverage:** 175 countries, 7 continents, 2000–2026
- **Accuracy:** 60% location+timing accuracy, 82% "practically useful" (per Google)
- **Limitations:** ~124K events (4.7%) fall outside country boundaries (ocean/border areas)

## License

MIT (this package). The underlying dataset is CC BY 4.0 (Google).

## Citation

If you use this package, please cite the original dataset:

> Google Research. *Groundsource: Turning News Reports into Data with Gemini.* Zenodo, 2026. DOI: [10.5281/zenodo.18647054](https://zenodo.org/records/18647054)
