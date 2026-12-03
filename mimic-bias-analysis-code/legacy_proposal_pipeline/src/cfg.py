"""Tiny config loader. Reads config.yaml from the project root."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path: str | None = None) -> dict:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def resolve(rel: str) -> Path:
    """Resolve a path from config relative to the project root."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
