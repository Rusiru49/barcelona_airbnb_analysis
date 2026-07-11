"""Small helper for loading the project's YAML config from anywhere in the repo."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path = None) -> dict:
    """Load config/config.yaml (or a custom path) and resolve all relative
    paths against the project root so scripts work regardless of the
    working directory they're launched from."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key, rel_path in cfg["paths"].items():
        cfg["paths"][key] = str(PROJECT_ROOT / rel_path)

    return cfg
