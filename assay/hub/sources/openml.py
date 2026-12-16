"""OpenML: thousands of tabular datasets, most openly licensed, no key needed.

OpenML's list API filters by exact name only, so search reads the list of
active datasets once (several megabytes, slow to serve), keeps it on disk
for a day, and matches names locally. Downloads take the Parquet copy OpenML serves, falling back to
ARFF where there is none.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from assay.hub.sources.base import (
    CatalogEntry,
    ItemNotFoundError,
    Kind,
    RemoteFile,
    SourceItem,
    get_json,
    make_client,
)

API = "https://www.openml.org/api/v1/json"
LIST_TTL_SECONDS = 24 * 3600
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _quality(item: dict[str, Any], name: str) -> int | None:
    for q in item.get("quality") or []:
        if isinstance(q, dict) and q.get("name") == name:
            try:
                return int(float(str(q.get("value"))))
            except (TypeError, ValueError):
                return None
    return None


class OpenMLSource:
    name = "openml"
    kinds: tuple[Kind, ...] = ("dataset",)

    def __init__(
        self,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.client = make_client(timeout, transport)
        self._cache_path = cache_path
        self._lock = threading.Lock()
        self._listed: list[dict[str, Any]] = []
        self._listed_at = 0.0

    def configured(self) -> bool:
        return True

    def auth_headers(self, url: str) -> dict[str, str]:
        return {}

    def _datasets(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._listed and time.time() - self._listed_at < LIST_TTL_SECONDS:
                return self._listed
            cached = self._read_cache()
            if cached is not None:
                return cached
            body = get_json(
                self.client, f"{API}/data/list/limit/10000/status/active", source=self.name
            )
            items = (body.get("data") or {}).get("dataset") or []
            keep = ("did", "name", "version", "licence", "quality")
            self._listed = [{k: i.get(k) for k in keep} for i in items if isinstance(i, dict)]
            self._listed_at = time.time()
            self._write_cache()
            return self._listed

    def _read_cache(self) -> list[dict[str, Any]] | None:
        if self._cache_path is None:
            return None
        try:
            if time.time() - self._cache_path.stat().st_mtime >= LIST_TTL_SECONDS:
                return None
            items = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(items, list):
            return None
        self._listed = [i for i in items if isinstance(i, dict)]
        self._listed_at = self._cache_path.stat().st_mtime
        return self._listed

    def _write_cache(self) -> None:
        if self._cache_path is None:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            partial = self._cache_path.with_suffix(".part")
            partial.write_text(json.dumps(self._listed), encoding="utf-8")
            partial.replace(self._cache_path)
        except OSError:
            pass  # a cache that cannot be written only costs speed

    def _entry(self, item: dict[str, Any]) -> CatalogEntry:
        did = str(item.get("did") or item.get("id"))
        rows = _quality(item, "NumberOfInstances")
        cols = _quality(item, "NumberOfFeatures")
        tags = [
            t for t in (f"{rows} rows" if rows else "", f"{cols} columns" if cols else "") if t
        ]
        return CatalogEntry(
            source=self.name,
            kind="dataset",
            ref=did,
            title=f"{item.get('name')} (v{item.get('version')})",
            url=f"https://www.openml.org/d/{did}",
            licence=item.get("licence"),
            task="tabular",
            tags=tags,
        )

    def search(
        self, query: str, kind: Kind, limit: int, task: str | None = None
    ) -> list[CatalogEntry]:
        if kind != "dataset":
            return []
        needle = query.strip().lower()
        ranked: list[tuple[int, int, dict[str, Any]]] = []
        for item in self._datasets():
            name = str(item.get("name") or "").lower()
            if needle and needle not in name:
                continue
            rank = 0 if name == needle else 1 if name.startswith(needle) else 2
            ranked.append((rank, int(item.get("version") or 0), item))
        ranked.sort(key=lambda r: (r[0], r[1]))
        return [self._entry(item) for _, _, item in ranked[:limit]]

    def describe(self, kind: Kind, ref: str) -> SourceItem:
        if kind != "dataset" or not ref.isdigit() or len(ref) > 9:
            raise ItemNotFoundError("OpenML imports are datasets, named by their numeric id")
        body = get_json(self.client, f"{API}/data/{ref}", source=self.name)
        info = body.get("data_set_description") or {}
        if not info:
            raise ItemNotFoundError("OpenML has no such dataset", ref=ref)
        entry = CatalogEntry(
            source=self.name,
            kind="dataset",
            ref=ref,
            title=f"{info.get('name')} (v{info.get('version')})",
            url=f"https://www.openml.org/d/{ref}",
            licence=info.get("licence"),
            task="tabular",
        )
        stem = (
            _SAFE_NAME.sub("_", str(info.get("name") or f"openml_{ref}"))[:64]
            or f"openml_{ref}"
        )
        parquet = info.get("parquet_url")
        if parquet:
            file = RemoteFile(path=f"{stem}.parquet", url=str(parquet))
        else:
            file = RemoteFile(path=f"{stem}.arff", url=str(info.get("url")))
        revision = str(info.get("md5_checksum") or f"v{info.get('version')}")
        return SourceItem(
            entry=entry,
            revision=revision,
            files=[file],
            extra={"default_target": info.get("default_target_attribute")},
        )
