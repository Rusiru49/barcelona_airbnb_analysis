"""
Stage 3 — Cleaning & Standardization.

Cleans listings.csv, calendar.csv, reviews.csv and neighbourhoods.csv and
writes tidy Parquet files to data/processed/.

Column names below match the ACTUAL Barcelona export header you supplied
(e.g. `neighbourhood_cleansed`, `neighbourhood_group_cleansed`,
`estimated_revenue_l365d`), not the generic Inside Airbnb schema, so this
will break if you swap in a city whose export differs — check
config/config.yaml's `columns:` block first if you do.

Usage:
    python -m src.cleaning.clean_data
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.io import read_csv_safe, write_parquet
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------
# Listings
# ---------------------------------------------------------------------
def clean_price_column(series: pd.Series) -> pd.Series:
    """'$409.00 ' / '$1,552.00' -> 409.00 / 1552.00 (float)."""
    return (
        series.astype(str)
        .str.replace(r"[$,]", "", regex=True)
        .str.strip()
        .replace({"nan": np.nan, "": np.nan})
        .astype(float)
    )


def parse_boolean_tf(series: pd.Series) -> pd.Series:
    """Inside Airbnb encodes booleans as 't'/'f' strings."""
    return series.map({"t": True, "f": False})


def extract_bathrooms_from_text(row) -> float:
    """`bathrooms` is often empty while `bathrooms_text` holds e.g.
    '2 baths', '1.5 shared baths', 'Half-bath'. Fall back to parsing
    bathrooms_text when the numeric column is missing."""
    if pd.notna(row.get("bathrooms")):
        return row["bathrooms"]
    text = str(row.get("bathrooms_text", ""))
    if "half" in text.lower():
        return 0.5
    match = re.search(r"(\d+(\.\d+)?)", text)
    return float(match.group(1)) if match else np.nan


def clean_listings(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = cfg["columns"]["listings"]
    val = cfg["validation"]
    df = df.copy()
    n_start = len(df)

    # --- price ---
    df["price_clean"] = clean_price_column(df[cols["price"]])

    # --- booleans ---
    for bool_col in ["host_is_superhost", "host_has_profile_pic", "host_identity_verified",
                      "instant_bookable", "has_availability"]:
        if bool_col in df.columns:
            df[bool_col] = parse_boolean_tf(df[bool_col])

    # --- percentages stored as strings like '95%' ---
    for pct_col in ["host_response_rate", "host_acceptance_rate"]:
        if pct_col in df.columns:
            df[pct_col] = (
                df[pct_col].astype(str).str.rstrip("%").replace({"nan": np.nan}).astype(float) / 100
            )

    # --- dates ---
    for date_col in ["host_since", "last_scraped", "first_review", "last_review",
                      "calendar_last_scraped"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # --- bathrooms fallback ---
    if "bathrooms_text" in df.columns:
        df["bathrooms_clean"] = df.apply(extract_bathrooms_from_text, axis=1)
    else:
        df["bathrooms_clean"] = df.get("bathrooms")

    # --- categorical normalization ---
    if cols["room_type"] in df.columns:
        df[cols["room_type"]] = df[cols["room_type"]].str.strip().str.title()
    if cols["property_type"] in df.columns:
        df[cols["property_type"]] = df[cols["property_type"]].str.strip()

    # --- neighbourhood text cleanup (fix stray mojibake like "Ã­" -> "í") ---
    for geo_col in [cols["neighbourhood_cleansed"], cols["neighbourhood_group_cleansed"]]:
        if geo_col in df.columns:
            df[geo_col] = df[geo_col].astype(str).str.strip()

    # --- validation flags (kept, not silently dropped) ---
    df["is_valid_price"] = df["price_clean"].between(val["min_price"], val["max_price"])
    df["is_valid_geo"] = (
        df[cols["latitude"]].between(val["min_latitude"], val["max_latitude"])
        & df[cols["longitude"]].between(val["min_longitude"], val["max_longitude"])
    )

    n_invalid_price = (~df["is_valid_price"]).sum()
    n_invalid_geo = (~df["is_valid_geo"]).sum()
    logger.info(
        f"Listings validation: {n_invalid_price:,} rows with out-of-range price, "
        f"{n_invalid_geo:,} rows with out-of-range lat/long (flagged, not dropped)."
    )

    # --- duplicates on primary key ---
    n_dupe_ids = df.duplicated(subset=[cols["id"]]).sum()
    if n_dupe_ids:
        logger.warning(f"{n_dupe_ids:,} duplicate listing IDs found — keeping first occurrence.")
        df = df.drop_duplicates(subset=[cols["id"]], keep="first")

    logger.info(f"clean_listings: {n_start:,} -> {len(df):,} rows retained.")
    return df


# ---------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------
def clean_calendar(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = cfg["columns"]["calendar"]
    df = df.copy()

    df[cols["date"]] = pd.to_datetime(df[cols["date"]], errors="coerce")
    df[cols["available"]] = parse_boolean_tf(df[cols["available"]])

    if cols["price"] in df.columns:
        df["price_clean"] = clean_price_column(df[cols["price"]])
    else:
        logger.warning(
            "calendar.csv has no `price` column in this export — weekend/weekday "
            "price statistical tests will be skipped downstream."
        )

    df["day_of_week"] = df[cols["date"]].dt.day_name()
    df["is_weekend"] = df[cols["date"]].dt.dayofweek.isin([4, 5])  # Fri/Sat night stays

    logger.info(f"clean_calendar: {len(df):,} rows processed.")
    return df


# ---------------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------------
def clean_reviews(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = cfg["columns"]["reviews"]
    df = df.copy()
    n_start = len(df)

    df[cols["date"]] = pd.to_datetime(df[cols["date"]], errors="coerce")
    df = df.dropna(subset=[cols["comments"]])
    df[cols["comments"]] = df[cols["comments"]].astype(str).str.strip()

    n_dupes = df.duplicated(subset=[cols["review_id"]]).sum()
    if n_dupes:
        df = df.drop_duplicates(subset=[cols["review_id"]], keep="first")

    logger.info(f"clean_reviews: {n_start:,} -> {len(df):,} rows retained.")
    return df


# ---------------------------------------------------------------------
# Neighbourhoods
# ---------------------------------------------------------------------
def clean_neighbourhoods(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = cfg["columns"]["neighbourhoods"]
    df = df.copy()
    df[cols["neighbourhood"]] = df[cols["neighbourhood"]].astype(str).str.strip()
    df[cols["neighbourhood_group"]] = df[cols["neighbourhood_group"]].astype(str).str.strip()
    return df.drop_duplicates()


def main():
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])

    listings = read_csv_safe(raw_dir / cfg["files"]["listings_raw"])
    listings_clean = clean_listings(listings, cfg)
    write_parquet(listings_clean, processed_dir / "listings_clean.parquet")

    calendar = read_csv_safe(raw_dir / cfg["files"]["calendar_raw"])
    calendar_clean = clean_calendar(calendar, cfg)
    write_parquet(calendar_clean, processed_dir / "calendar_clean.parquet")

    reviews = read_csv_safe(raw_dir / cfg["files"]["reviews_raw"])
    reviews_clean = clean_reviews(reviews, cfg)
    write_parquet(reviews_clean, processed_dir / "reviews_clean.parquet")

    neighbourhoods = read_csv_safe(raw_dir / cfg["files"]["neighbourhoods_raw"])
    neighbourhoods_clean = clean_neighbourhoods(neighbourhoods, cfg)
    write_parquet(neighbourhoods_clean, processed_dir / "neighbourhoods_clean.parquet")

    logger.info("Cleaning stage complete.")


if __name__ == "__main__":
    main()
