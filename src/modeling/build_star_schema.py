"""
Stage 5 — Data Modeling.

Loads all processed Parquet tables into a local DuckDB database and
executes sql/star_schema.sql to build the dimensional model
(dim_listing, dim_host, dim_neighbourhood, dim_date, fact_calendar).

DuckDB was chosen over PostgreSQL/SQLite for this project (see the
Decision Log in the final report) because: it needs zero server setup,
reads Parquet natively at high speed, and its SQL dialect is close
enough to Postgres that the model is portable if this needed to move to
a managed warehouse later. Trade-off accepted: no concurrent multi-user
writes, which is irrelevant for a single-analyst batch pipeline like
this one.

Usage:
    python -m src.modeling.build_star_schema
"""
from pathlib import Path
import duckdb

from src.utils.config import load_config, PROJECT_ROOT
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])
    db_path = Path(cfg["paths"]["duckdb_path"])
    db_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))

    # Register processed Parquet files as views DuckDB can query directly
    table_files = {
        "listing_master": processed_dir / "listing_master.parquet",
        "neighbourhood_aggregates": processed_dir / "neighbourhood_aggregates.parquet",
        "calendar_clean": processed_dir / "calendar_clean.parquet",
        "reviews_clean": processed_dir / "reviews_clean.parquet",
    }

    for name, path in table_files.items():
        if not path.exists():
            logger.error(f"Missing processed file for '{name}': {path}. Run enrichment first.")
            return
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
        logger.info(f"Registered view: {name}")

    sql_path = PROJECT_ROOT / "sql" / "star_schema.sql"
    sql_script = sql_path.read_text(encoding="utf-8")

    # Strip commented-out example queries at the bottom before executing
    statements = [
        s.strip() for s in sql_script.split(";")
        if s.strip() and not s.strip().startswith("--")
    ]
    for stmt in statements:
        con.execute(stmt)

    tables = con.execute("SHOW TABLES").fetchall()
    logger.info(f"Star schema built. Tables in {db_path.name}: {[t[0] for t in tables]}")

    for t in ["dim_listing", "dim_host", "dim_neighbourhood", "dim_date", "fact_calendar"]:
        count = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        logger.info(f"  {t}: {count:,} rows")

    con.close()


if __name__ == "__main__":
    main()
