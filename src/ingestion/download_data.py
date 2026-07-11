"""
Stage 1 — Ingestion.

Downloads the Barcelona Inside Airbnb file set into data/raw/.

Two modes:
  1. Auto-discovery: scrapes the public "Get the Data" page for this city
     and finds the current listings/calendar/reviews/neighbourhoods links.
  2. Manual: if auto-discovery fails (Inside Airbnb periodically reshuffles
     page markup) or you already have direct URLs, put them in
     config/config.yaml under city.manual_urls and re-run.

Usage:
    python -m src.ingestion.download_data
"""
import re
import requests
from pathlib import Path
from bs4 import BeautifulSoup

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; DataEngIntern/1.0)"}


def discover_city_links(get_the_data_url: str, city: str) -> dict:
    """Parse the Inside Airbnb download page and pull out links whose URL
    path contains the target city name and ends in a known filename."""
    logger.info(f"Discovering data links for '{city}' from {get_the_data_url}")
    resp = requests.get(get_the_data_url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    wanted_files = {
        "listings": "listings.csv.gz",
        "calendar": "calendar.csv.gz",
        "reviews": "reviews.csv.gz",
        "neighbourhoods": "neighbourhoods.csv",
        "neighbourhoods_geojson": "neighbourhoods.geojson",
    }

    found = {}
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if city.lower() not in href.lower():
            continue
        for key, filename in wanted_files.items():
            if href.rstrip("/").endswith(filename) and key not in found:
                found[key] = href

    missing = set(wanted_files) - set(found)
    if missing:
        logger.warning(
            f"Auto-discovery could not find links for: {sorted(missing)}. "
            f"Fill in config.city.manual_urls for these and re-run."
        )
    return found


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading {url} -> {dest}")
    with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    logger.info(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    cfg = load_config()
    city = cfg["city"]["name"]
    raw_dir = Path(cfg["paths"]["raw_dir"])

    manual = cfg["city"].get("manual_urls", {}) or {}
    links = {k: v for k, v in manual.items() if v}

    if len(links) < 4:  # not everything supplied manually -> try auto-discovery
        try:
            discovered = discover_city_links(cfg["city"]["get_the_data_url"], city)
            for k, v in discovered.items():
                links.setdefault(k, v)
        except Exception as e:
            logger.error(f"Auto-discovery failed: {e}. Falling back to manual_urls only.")

    filename_map = {
        "listings": cfg["files"]["listings_raw"],
        "calendar": cfg["files"]["calendar_raw"],
        "reviews": cfg["files"]["reviews_raw"],
        "neighbourhoods": cfg["files"]["neighbourhoods_raw"],
        "neighbourhoods_geojson": cfg["files"]["neighbourhoods_geojson_raw"],
    }

    if not links:
        logger.error(
            "No data links available (auto-discovery empty and no manual_urls set). "
            "Go to https://insideairbnb.com/get-the-data/, find the Barcelona section, "
            "copy the listings.csv.gz / calendar.csv.gz / reviews.csv.gz / "
            "neighbourhoods.csv / neighbourhoods.geojson links, and paste them into "
            "config/config.yaml under city.manual_urls."
        )
        return

    for key, url in links.items():
        dest = raw_dir / filename_map[key]
        try:
            download_file(url, dest)
        except Exception as e:
            logger.error(f"Failed to download {key} from {url}: {e}")

    logger.info("Ingestion complete. Files available under data/raw/.")


if __name__ == "__main__":
    main()
