"""Thin wrappers around pandas I/O with consistent compression handling
and defensive error messages, used by every pipeline stage."""
from pathlib import Path
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def read_csv_safe(path: str | Path, **kwargs) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Expected data file not found: {path}\n"
            f"Did you run `python -m src.ingestion.download_data` first?"
        )
    compression = "gzip" if path.suffix == ".gz" else "infer"
    df = pd.read_csv(path, compression=compression, low_memory=False, **kwargs)
    logger.info(f"Loaded {path.name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
    return df


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info(f"Wrote {path.name}: {df.shape[0]:,} rows x {df.shape[1]} cols -> {path}")


def read_parquet(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expected processed file not found: {path}")
    return pd.read_parquet(path)
