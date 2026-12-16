"""Where the hub keeps imports and caches."""

from __future__ import annotations

from pathlib import Path

from assay.core.config import get_settings


def hub_dir() -> Path:
    settings = get_settings()
    configured = settings.hub.hub_dir
    if configured is None:
        return settings.paths.artifacts_dir / "hub"
    return (
        configured
        if configured.is_absolute()
        else settings.paths.artifacts_dir.parent / configured
    )
