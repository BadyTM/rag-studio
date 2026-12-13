"""Model prices, from data/pricing.json and never from code.

The file in the project is the seed. A copy in the data folder, if there is
one, wins: that is the one the Settings screen will edit.
"""

import json
from functools import lru_cache
from pathlib import Path

from .. import config

SEED = config.PACKAGE.parent / "data" / "pricing.json"


def path() -> Path:
    local = config.home() / "pricing.json"
    return local if local.exists() else SEED


@lru_cache(maxsize=4)
def _load(location: str, modified: float) -> dict:
    return json.loads(Path(location).read_text(encoding="utf-8"))


def table() -> dict:
    location = path()
    return _load(str(location), location.stat().st_mtime)


def known(model: str) -> bool:
    return model in table()["models"]


def cost(model: str, input_tokens: int = 0, output_tokens: int = 0,
         cache_read: int = 0, cache_write: int = 0) -> float:
    """USD for one call; 0 for a model with no price (Ollama, or unknown)."""
    prices = table()["models"].get(model)
    if prices is None:
        return 0.0
    long = prices.get("long_context")
    if long and input_tokens + cache_read + cache_write > long["above_input_tokens"]:
        prices = {**prices, "input": long["input"], "output": long["output"]}
    per_token = 1 / 1_000_000
    return (input_tokens * prices["input"] + output_tokens * prices["output"]
            + cache_read * prices.get("cache_read", prices["input"])
            + cache_write * prices.get("cache_write", prices["input"])) * per_token
