"""A full pipeline configuration, validated against one schema.

A configuration is plain JSON grouped by stage. `parsing` + `chunking` decide a
chunk set; `embedding` decides the vectors; everything after is query time
and never re-indexes. `normalize` fills defaults and refuses anything unknown,
so a stored configuration always means exactly one thing.
"""

import hashlib
import json

from . import chunking, techniques
from .llm import BACKENDS

EFFORTS = ("low", "medium", "high", "xhigh", "max")


class ConfigError(Exception):
    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


def _choice(*options):
    return lambda value: value in options


def _int(low, high):
    return lambda value: isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def _number(low, high):
    return lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


def _bool(value):
    return isinstance(value, bool)


def _text(value):
    return isinstance(value, str) and 0 < len(value) <= 200


def _optional(check):
    return lambda value: value is None or check(value)


# stage -> field -> (default, check)
SCHEMA = {
    "parsing": {
        "headers": (True, _bool), "dehyphenate": (True, _bool), "whitespace": (True, _bool),
    },
    "chunking": {
        "strategy": ("recursive", _choice(*chunking.STRATEGIES)),
        "size": (512, _int(1, 40_000)), "overlap": (64, _int(0, 20_000)), "min_size": (64, _int(0, 20_000)),
        "unit": ("tokens", _choice(*chunking.UNITS)),
        "prepend_title": (False, _bool), "prepend_heading": (False, _bool),
        "breakpoint": (90, _int(50, 99)),            # semantic: percentile of topic shift to cut at
    },
    "contextual": {
        # llm: a model writes 1-2 sentences situating each chunk; searched with it, never shown as source.
        # Not on the paid API: a call per chunk there would need the Batch API, which the app does not use yet.
        "method": ("none", _choice("none", "llm")),
        "backend": ("ollama", _choice("ollama", "cli")),
        "model": ("qwen3:8b", _text),
    },
    "embedding": {
        "model": ("bge-m3", _text),
    },
    "routing": {
        "top_n": (0, _int(0, 50)),                    # search only the N documents whose summary fits best; 0 = off
    },
    "retrieval": {
        "method": ("hybrid", _choice("dense", "bm25", "hybrid")),
        "top_k": (6, _int(1, 50)),
        "min_score": (0.0, _number(-1, 1)),          # on dense cosine; 0 = off, keeps everything
        "fusion": ("rrf", _choice("rrf", "weighted")),
        "rrf_k": (60, _int(1, 1000)),
        "alpha": (0.5, _number(0, 1)),                # weight of dense in weighted fusion
        "k1": (1.2, _number(0, 5)), "b": (0.75, _number(0, 1)),
        "fold": (True, _bool),                        # BM25: fold diacritics (é -> e)
        "stem": (0, _int(0, 12)),                     # BM25: keep only the first N letters; 0 = off
        "mmr": (False, _bool), "mmr_lambda": (0.7, _number(0, 1)), "fetch_k": (30, _int(1, 200)),
    },
    "query": {
        "transform": ("none", _choice(*techniques.TRANSFORMS)),   # multi-query or HyDE, by the answer model
        "variants": (3, _int(1, 6)),                  # multi-query: other wordings searched besides the question
    },
    "rerank": {
        "method": ("none", _choice(*techniques.RERANKS)),      # llm: the answer model orders the candidates
        "candidates": (20, _int(2, 50)),              # retrieved for the model to choose top-k from
    },
    "context": {
        "max_tokens": (3000, _int(100, 200_000)),
        "order": ("score", _choice("score", "document", "edges")),
        "merge_adjacent": (True, _bool),
        "neighbors": (0, _int(0, 3)),                 # parent expansion: chunks before and after each hit
    },
    "conversation": {
        "history_turns": (3, _int(0, 20)),            # earlier question/answer pairs a follow-up is condensed with
    },
    "generation": {
        "backend": ("ollama", _choice(*BACKENDS)),
        "model": ("qwen3:8b", _text),
        "max_tokens": (1024, _int(16, 64_000)),
        "num_ctx": (8192, _int(512, 262_144)),
        "effort": (None, _optional(_choice(*EFFORTS))),
        "temperature": (0.2, _optional(_number(0, 2))),
        "strict": (True, _bool),                      # answer only from the sources
    },
}


def defaults() -> dict:
    return {stage: {name: default for name, (default, _) in fields.items()} for stage, fields in SCHEMA.items()}


def normalize(config: dict | None) -> dict:
    """Defaults filled in; ConfigError for an unknown stage, field or a bad value."""
    config = config or {}
    if not isinstance(config, dict):
        raise ConfigError("invalid_config")
    unknown = set(config) - set(SCHEMA)
    if unknown:
        raise ConfigError("unknown_stage", stage=sorted(unknown)[0])
    result = {}
    for stage, fields in SCHEMA.items():
        given = config.get(stage) or {}
        if not isinstance(given, dict):
            raise ConfigError("invalid_config", stage=stage)
        extra = set(given) - set(fields)
        if extra:
            raise ConfigError("unknown_field", stage=stage, field=sorted(extra)[0])
        result[stage] = {}
        for name, (default, check) in fields.items():
            value = given.get(name, default)
            if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if not check(value):
                raise ConfigError("invalid_value", stage=stage, field=name)
            result[stage][name] = value
    chunk = result["chunking"]
    try:
        chunking.Params(**chunk).in_chars(4.0)
    except chunking.ChunkingError as error:
        raise ConfigError(error.code, stage="chunking") from error
    return result


def chunk_params(config: dict) -> chunking.Params:
    return chunking.Params(**config["chunking"])


def index_form(config: dict) -> dict:
    """What decides a chunk set: parsing + chunking, the embedding model when it finds the
    cuts (semantic), the contextual model when it writes into the chunks. Settings that do
    not apply are left out, so a chunk set made before they existed keeps its identity."""
    chunk = dict(config["chunking"])
    form = {"parsing": config["parsing"], "chunking": chunk}
    if chunk["strategy"] == "semantic":
        form["semantic_model"] = config["embedding"]["model"]
    else:
        chunk.pop("breakpoint", None)
    contextual = config.get("contextual", {"method": "none"})
    if contextual["method"] != "none":
        form["contextual"] = contextual
    return form


def chunk_set_key(config: dict) -> tuple[str, str]:
    """(hash, canonical JSON) of what decides a chunk set (`index_form`)."""
    canonical = json.dumps(index_form(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest(), canonical
