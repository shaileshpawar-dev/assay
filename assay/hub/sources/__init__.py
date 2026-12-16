"""Hub sources by name. One instance each per process, built on first use."""

from __future__ import annotations

import threading

from assay.core.config import get_settings
from assay.hub.sources.base import Source, SourceNotConfiguredError

_LOCK = threading.Lock()
_SOURCES: dict[str, Source] = {}


def _build(name: str) -> Source:
    timeout = get_settings().hub.timeout_seconds
    if name == "huggingface":
        from assay.hub.sources.huggingface import HuggingFaceSource

        return HuggingFaceSource(timeout=timeout)
    if name == "kaggle":
        from assay.hub.sources.kaggle import KaggleSource

        return KaggleSource(timeout=timeout)
    if name == "openml":
        from assay.hub.paths import hub_dir
        from assay.hub.sources.openml import OpenMLSource

        return OpenMLSource(
            timeout=timeout, cache_path=hub_dir() / "cache" / "openml_datasets.json"
        )
    raise SourceNotConfiguredError(f"unknown hub source {name!r}", source=name)


def enabled_sources() -> list[str]:
    return list(get_settings().hub.sources)


def get_source(name: str) -> Source:
    if name not in enabled_sources():
        raise SourceNotConfiguredError(f"hub source {name!r} is not enabled", source=name)
    with _LOCK:
        if name not in _SOURCES:
            _SOURCES[name] = _build(name)
        return _SOURCES[name]


def set_source(name: str, source: Source | None) -> None:
    """Replace a source (tests), or drop it so the next use rebuilds it."""
    with _LOCK:
        if source is None:
            _SOURCES.pop(name, None)
        else:
            _SOURCES[name] = source
