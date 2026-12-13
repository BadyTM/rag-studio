"""The settings the app knows, their defaults and what values they accept.

A setting not listed here cannot be stored. The API checks every write against
this table, so the frontend cannot fill the database with keys nobody reads.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

LANGUAGES = ("en", "cs")
ZOOM_LEVELS = (90, 100, 115, 130)
MIN_WINDOW = (1180, 720)


@dataclass(frozen=True)
class Setting:
    default: Any
    valid: Callable[[Any], bool]


def _is_int(value: Any) -> bool:
    # bool is a subclass of int, and True is not a window width.
    return isinstance(value, int) and not isinstance(value, bool)


def _collapsed(value: Any) -> bool:
    return (isinstance(value, dict) and len(value) <= 100
            and all(isinstance(key, str) and len(key) <= 80 and isinstance(folded, bool)
                    for key, folded in value.items()))


def _geometry(value: Any) -> bool:
    """{width, height, x, y} of the normal (not maximized) window, plus `maximized`."""
    if not isinstance(value, dict) or not {"width", "height", "x", "y"} <= set(value) <= {"width", "height", "x", "y", "maximized"}:
        return False
    if not isinstance(value.get("maximized", False), bool):
        return False
    if not all(_is_int(value[key]) for key in ("width", "height")):
        return False
    if not all(value[key] is None or _is_int(value[key]) for key in ("x", "y")):
        return False
    return value["width"] >= MIN_WINDOW[0] and value["height"] >= MIN_WINDOW[1]


def _model_name(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 200


def _answer_model(value: Any) -> bool:
    """{backend: api | cli | ollama, model: name}."""
    return (isinstance(value, dict) and set(value) == {"backend", "model"}
            and value["backend"] in ("api", "cli", "ollama") and _model_name(value["model"]))


def _active_config(value: Any) -> bool:
    """{config: a complete normalized pipeline configuration, label: what the sidebar shows}."""
    from . import pipeline          # pipeline imports the LLM layer; settings is imported by the repo

    if not (isinstance(value, dict) and set(value) == {"config", "label"} and _model_name(value["label"])):
        return False
    try:
        return pipeline.normalize(value["config"]) == value["config"]
    except pipeline.ConfigError:
        return False


SETTINGS: dict[str, Setting] = {
    # None until the first launch decides from the Windows display language.
    "ui.language": Setting(None, lambda value: value in LANGUAGES),
    "ui.zoom": Setting(100, lambda value: _is_int(value) and value in ZOOM_LEVELS),
    "window.geometry": Setting(None, _geometry),
    # Which sections are folded, by section id (the window forgets browser storage on restart).
    "ui.collapsed": Setting({}, _collapsed),
    # Model slots. None until chosen on the Models screen.
    "models.answer": Setting(None, lambda value: value is None or _answer_model(value)),
    "models.embedding": Setting(None, lambda value: value is None or _model_name(value)),
    "models.generator": Setting(None, lambda value: value is None or _answer_model(value)),
    "models.condense": Setting(None, lambda value: value is None or _answer_model(value)),
    "models.summaries": Setting(None, lambda value: value is None or _answer_model(value)),
    "models.judge": Setting(None, lambda value: value is None or _answer_model(value)),
    # The configuration Ask mode answers with, chosen from an experiment run (or the Playground).
    "pipeline.active": Setting(None, lambda value: value is None or _active_config(value)),
}


class UnknownSetting(KeyError):
    pass


class InvalidSetting(ValueError):
    pass


def validate(key: str, value: Any) -> None:
    setting = SETTINGS.get(key)
    if setting is None:
        raise UnknownSetting(key)
    if not setting.valid(value):
        raise InvalidSetting(key)


def with_defaults(stored: dict[str, Any]) -> dict[str, Any]:
    """Every known setting: the stored value, else its default. Unknown keys dropped."""
    return {key: stored.get(key, setting.default) for key, setting in SETTINGS.items()}
