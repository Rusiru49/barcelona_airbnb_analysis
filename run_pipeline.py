"""
Top-level orchestrator — runs the full pipeline end to end in order:
  1. Ingestion       (download raw files)
  2. Profiling       (data quality report)
  3. Cleaning        (standardize + validate)
  4. Enrichment      (joins + derived fields)
  5. Modeling        (DuckDB star schema)
  6. EDA             (figures + interpretations)
  7. Statistics      (hypothesis tests)

Each stage is also independently runnable as `python -m src.<stage>.<module>`
for iterative development — this script is the "run everything" convenience
entry point referenced in the README's reproducibility instructions.

Usage:
    python run_pipeline.py [--skip-download]
"""
import argparse
import sys
import time

from src.utils.logger import get_logger

logger = get_logger("pipeline")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip ingestion (use if data/raw/*.csv.gz already populated manually).",
    )
    args = parser.parse_args()

    stages = []
    if not args.skip_download:
        from src.ingestion import download_data
        stages.append(("Ingestion", download_data.main))

    from src.profiling import profile_data
    from src.cleaning import clean_data
    from src.enrichment import enrich_data
    from src.modeling import build_star_schema
    from src.eda import generate_eda
    from src.stats import hypothesis_tests

    stages += [
        ("Profiling", profile_data.main),
        ("Cleaning", clean_data.main),
        ("Enrichment", enrich_data.main),
        ("Modeling", build_star_schema.main),
        ("EDA", generate_eda.main),
        ("Statistics", hypothesis_tests.main),
    ]

    for name, func in stages:
        logger.info(f"===== STAGE: {name} =====")
        start = time.time()
        try:
            func()
        except Exception:
            logger.exception(f"Stage '{name}' failed. Halting pipeline.")
            sys.exit(1)
        logger.info(f"Stage '{name}' finished in {time.time() - start:.1f}s")

    logger.info("Pipeline complete. See reports/ for outputs.")


if __name__ == "__main__":
    main()
