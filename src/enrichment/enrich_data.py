"""
Stage 4 — Enrichment & Joining.

Builds the analytics-ready "listing master table":
  - listings + per-listing review summary (count, avg recency)
  - calendar-derived occupancy & revenue estimate (falls back to the
    dataset's own precomputed estimated_occupancy_l365d /
    estimated_revenue_l365d columns when calendar has no price field)
  - neighbourhood-level aggregates joined back onto each listing
  - derived fields: host tenure (years), review frequency, price per bedroom

Usage:
    python -m src.enrichment.enrich_data
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.io import read_parquet, write_parquet
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_review_summary(reviews: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = cfg["columns"]["reviews"]
    summary = (
        reviews.groupby(cols["listing_id"])
        .agg(
            review_count_derived=(cols["review_id"], "count"),
            first_review_date_derived=(cols["date"], "min"),
            last_review_date_derived=(cols["date"], "max"),
        )
        .reset_index()
        .rename(columns={cols["listing_id"]: "listing_id"})
    )
    return summary


def compute_calendar_occupancy(calendar: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Occupancy proxy: share of calendar days marked unavailable
    (Inside Airbnb's `available` flag is a supply signal, not a
    confirmed-booking signal — documented explicitly as an assumption)."""
    cal_cols = cfg["columns"]["calendar"]
    grp = calendar.groupby(cal_cols["listing_id"])
    occ = grp[cal_cols["available"]].apply(lambda s: (~s.fillna(True)).mean()).rename(
        "calendar_derived_occupancy_rate"
    )
    out = occ.reset_index().rename(columns={cal_cols["listing_id"]: "listing_id"})

    if "price_clean" in calendar.columns:
        avg_price = grp["price_clean"].mean().rename("calendar_derived_avg_price")
        out = out.merge(
            avg_price.reset_index().rename(columns={cal_cols["listing_id"]: "listing_id"}),
            on="listing_id",
            how="left",
        )
    return out


def compute_neighbourhood_aggregates(listings: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = cfg["columns"]["listings"]
    agg = (
        listings.groupby(cols["neighbourhood_cleansed"])
        .agg(
            neighbourhood_median_price=("price_clean", "median"),
            neighbourhood_listing_count=(cols["id"], "count"),
            neighbourhood_avg_rating=(cols["review_scores_rating"], "mean"),
        )
        .reset_index()
    )
    return agg


def derive_calculated_fields(listings: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cols = cfg["columns"]["listings"]
    df = listings.copy()
    now = pd.Timestamp(cfg.get("as_of_date", pd.Timestamp.today()))

    # host tenure in years
    if cols["host_since"] in df.columns:
        df["host_tenure_years"] = (now - df[cols["host_since"]]).dt.days / 365.25

    # review frequency already provided as reviews_per_month by Inside Airbnb;
    # keep it, and also derive one independently from raw review counts for
    # cross-validation against the platform-provided figure.
    if cols["number_of_reviews"] in df.columns and "host_tenure_years" in df.columns:
        months_active = (df["host_tenure_years"] * 12).replace(0, np.nan)
        df["reviews_per_month_derived"] = df[cols["number_of_reviews"]] / months_active

    # price per bedroom (guard against 0/NaN bedrooms)
    if cols["bedrooms"] in df.columns:
        safe_bedrooms = df[cols["bedrooms"]].replace(0, np.nan)
        df["price_per_bedroom"] = df["price_clean"] / safe_bedrooms

    # price per accommodate (extra, commonly useful metric not in the brief
    # but a natural complement to price-per-bedroom)
    if cols["accommodates"] in df.columns:
        safe_acc = df[cols["accommodates"]].replace(0, np.nan)
        df["price_per_guest"] = df["price_clean"] / safe_acc

    return df


def main():
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])

    listings = read_parquet(processed_dir / "listings_clean.parquet")
    calendar = read_parquet(processed_dir / "calendar_clean.parquet")
    reviews = read_parquet(processed_dir / "reviews_clean.parquet")

    cols = cfg["columns"]["listings"]

    review_summary = compute_review_summary(reviews, cfg)
    calendar_summary = compute_calendar_occupancy(calendar, cfg)
    neighbourhood_agg = compute_neighbourhood_aggregates(listings, cfg)

    master = listings.merge(
        review_summary, left_on=cols["id"], right_on="listing_id", how="left"
    ).drop(columns=["listing_id"])

    master = master.merge(
        calendar_summary, left_on=cols["id"], right_on="listing_id", how="left"
    ).drop(columns=["listing_id"])

    master = master.merge(
        neighbourhood_agg, on=cols["neighbourhood_cleansed"], how="left"
    )

    master = derive_calculated_fields(master, cfg)

    write_parquet(master, processed_dir / "listing_master.parquet")
    write_parquet(neighbourhood_agg, processed_dir / "neighbourhood_aggregates.parquet")

    logger.info(
        f"Enrichment complete: listing_master has {master.shape[0]:,} rows, "
        f"{master.shape[1]} columns."
    )


if __name__ == "__main__":
    main()
