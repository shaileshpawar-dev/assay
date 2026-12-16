"""Kaggle: datasets.

Kaggle's API needs the user's own credentials for every call, search
included. Assay reads them the way Kaggle's own tool does: ``KAGGLE_USERNAME``
and ``KAGGLE_KEY`` (or the ``ASSAY_`` forms), ``KAGGLE_API_TOKEN``, or the
``kaggle.json`` file Kaggle hands out. They are sent only to kaggle.com and are
never logged or stored.

A competition's data needs its rules accepted on Kaggle first; until then the
download is refused, and Assay says so. Models are imported from Hugging Face.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from assay.hub.sources.base import (
    CatalogEntry,
    ItemNotFoundError,
    Kind,
    RemoteFile,
    SourceItem,
    SourceNotConfiguredError,
    get_json,
    make_client,
)

BASE = "https://www.kaggle.com"
API = f"{BASE}/api/v1"
_REF = re.compile(r"^[A-Za-z0-9][\w-]{0,63}/[A-Za-z0-9][\w.-]{0,127}$")


def valid_ref(ref: str) -> bool:
    return bool(_REF.match(ref)) and ".." not in ref


def _pick(item: dict[str, Any], *names: str) -> Any:
    for name in names:
        if item.get(name) is not None:
            return item[name]
    return None


def _credentials() -> dict[str, str]:
    """Headers for Kaggle, from wherever the user keeps their credentials."""
    token = os.environ.get("ASSAY_KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}
    user = os.environ.get("ASSAY_KAGGLE_USERNAME") or os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("ASSAY_KAGGLE_KEY") or os.environ.get("KAGGLE_KEY")
    if not (user and key):
        config_dir = os.environ.get("KAGGLE_CONFIG_DIR")
        path = (
            Path(config_dir) / "kaggle.json"
            if config_dir
            else Path.home() / ".kaggle/kaggle.json"
        )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            user, key = data.get("username"), data.get("key")
        except (OSError, ValueError, AttributeError):
            return {}
    if not (user and key):
        return {}
    raw = base64.b64encode(f"{user}:{key}".encode()).decode()
    return {"Authorization": f"Basic {raw}"}


class KaggleSource:
    name = "kaggle"
    kinds: tuple[Kind, ...] = ("dataset",)

    def __init__(
        self,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._headers = headers if headers is not None else _credentials()
        self.client = make_client(timeout, transport)

    def configured(self) -> bool:
        return bool(self._headers)

    def auth_headers(self, url: str) -> dict[str, str]:
        return dict(self._headers) if url.startswith(BASE + "/") else {}

    def _require(self) -> None:
        if not self.configured():
            raise SourceNotConfiguredError(
                "Kaggle needs your own API credentials: set KAGGLE_USERNAME and KAGGLE_KEY, "
                "or place kaggle.json in ~/.kaggle",
                source=self.name,
            )

    def _entry(self, item: dict[str, Any]) -> CatalogEntry:
        ref = str(_pick(item, "ref", "datasetRef") or "")
        tags = [
            str(t.get("name") if isinstance(t, dict) else t) for t in item.get("tags") or []
        ]
        return CatalogEntry(
            source=self.name,
            kind="dataset",
            ref=ref,
            title=str(_pick(item, "title", "datasetTitle") or ref),
            url=f"{BASE}/datasets/{ref}",
            licence=_pick(item, "licenseName", "license_name"),
            tags=tags[:12],
            downloads=_pick(item, "downloadCount", "download_count"),
            likes=_pick(item, "voteCount", "vote_count"),
            size_bytes=_pick(item, "totalBytes", "total_bytes"),
            updated=_pick(item, "lastUpdated", "last_updated"),
        )

    def search(
        self, query: str, kind: Kind, limit: int, task: str | None = None
    ) -> list[CatalogEntry]:
        if kind != "dataset":
            return []
        self._require()
        url = f"{API}/datasets/list"
        items = get_json(
            self.client,
            url,
            source=self.name,
            params={"search": query, "page": 1},
            headers=self.auth_headers(url),
        )
        return [self._entry(item) for item in items if isinstance(item, dict)][:limit]

    def describe(self, kind: Kind, ref: str) -> SourceItem:
        if kind != "dataset":
            raise ItemNotFoundError(
                "Kaggle imports are datasets; import models from Hugging Face"
            )
        if not valid_ref(ref):
            raise ItemNotFoundError("not a Kaggle dataset reference (owner/slug)", ref=ref)
        self._require()
        url = f"{API}/datasets/view/{ref}"
        info = get_json(self.client, url, source=self.name, headers=self.auth_headers(url))
        entry = self._entry(info if info.get("ref") else {**info, "ref": ref})
        version = _pick(info, "currentVersionNumber", "current_version_number")
        if version is None:
            versions = info.get("versions") or []
            version = max((v.get("versionNumber", 0) for v in versions), default=None)
        if version is None:
            raise ItemNotFoundError("Kaggle reported no version for this dataset", ref=ref)
        archive = RemoteFile(
            path=f"{ref.split('/')[1]}.zip",
            url=f"{API}/datasets/download/{ref}?datasetVersionNumber={int(version)}",
            size=entry.size_bytes,
            archive=True,
        )
        return SourceItem(entry=entry, revision=str(int(version)), files=[archive])
