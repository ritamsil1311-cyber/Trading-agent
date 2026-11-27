"""Config loading and logging setup."""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).parent


def env_duplicates(path: Path) -> dict[str, list[int]]:
    """Variable names defined more than once in .env, with line numbers. Never returns values.

    python-dotenv keeps the FIRST definition when the variable isn't already set, so a new key pasted
    below an old one is silently ignored.
    """
    seen: dict[str, list[int]] = {}
    if path.exists():
        for i, line in enumerate(path.read_text().splitlines(), 1):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name = line.split("=", 1)[0].replace("export ", "").strip()
                seen.setdefault(name, []).append(i)
    return {k: v for k, v in seen.items() if len(v) > 1}


def load_config(path: str | Path = ROOT / "config.yaml") -> dict[str, Any]:
    try:
        from dotenv import load_dotenv
        for name, lines in env_duplicates(ROOT / ".env").items():
            logging.getLogger("settings").warning(
                ".env defines %s %d times (lines %s); the FIRST one is used. Delete the old line.",
                name, len(lines), ", ".join(map(str, lines)))
        load_dotenv(ROOT / ".env")
        load_dotenv(ROOT.parent / ".env")          # shared keys in Trader/.env (never overrides)
    except ImportError:
        pass
    with open(path) as f:
        return yaml.safe_load(f)


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "pdfminer", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def load_symbols(path: str | Path) -> list[dict[str, str]]:
    """CSV with columns symbol,bse_code,company_name."""
    with open(path) as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]
