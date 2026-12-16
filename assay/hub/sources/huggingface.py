"""Hugging Face Hub: models and datasets.

Uses the Hub's public REST API. Search and public downloads need no token; a
gated model (Llama, Gemma) needs the user to accept its terms on Hugging Face
once, and a token from that account in ``HF_TOKEN`` (or ``ASSAY_HF_TOKEN``).
"""

from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import quote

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

BASE = "https://huggingface.co"
_REF = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}(/[A-Za-z0-9][\w.-]{0,95})?$")
_SHA = re.compile(r"^[0-9a-f]{40}$")


def valid_ref(ref: str) -> bool:
    return bool(_REF.match(ref)) and ".." not in ref


def _licence_from_tags(tags: list[str]) -> str | None:
    for tag in tags:
        if tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return None


def _task_from(item: dict[str, Any]) -> str | None:
    if item.get("pipeline_tag"):
        return str(item["pipeline_tag"])
    for tag in item.get("tags") or []:
        if tag.startswith("task_categories:"):
            return str(tag.split(":", 1)[1])
    return None


def _plain_tags(tags: list[str]) -> list[str]:
    keep = []
    for tag in tags:
        if ":" in tag and not tag.startswith(("language:", "task_categories:", "domain:")):
            continue
        keep.append(tag.split(":", 1)[-1])
    return keep[:12]


class HuggingFaceSource:
    name = "huggingface"
    kinds: tuple[Kind, ...] = ("model", "dataset")

    def __init__(
        self,
        token: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token = token or os.environ.get("ASSAY_HF_TOKEN") or os.environ.get("HF_TOKEN")
        self.client = make_client(timeout, transport)

    def configured(self) -> bool:
        return True  # public search and downloads need no token

    @property
    def has_token(self) -> bool:
        return bool(self._token)

    def auth_headers(self, url: str) -> dict[str, str]:
        if self._token and url.startswith(BASE + "/"):
            return {"Authorization": f"Bearer {self._token}"}
        return {}

    def _api(self, kind: Kind) -> str:
        return f"{BASE}/api/{'models' if kind == 'model' else 'datasets'}"

    def _page(self, kind: Kind, ref: str) -> str:
        return f"{BASE}/{ref}" if kind == "model" else f"{BASE}/datasets/{ref}"

    def _entry(self, kind: Kind, item: dict[str, Any]) -> CatalogEntry:
        ref = str(item.get("id") or item.get("modelId") or "")
        tags = [str(t) for t in item.get("tags") or []]
        card = item.get("cardData") or {}
        licence = card.get("license") if isinstance(card, dict) else None
        if isinstance(licence, list):
            licence = licence[0] if licence else None
        return CatalogEntry(
            source=self.name,
            kind=kind,
            ref=ref,
            title=ref,
            url=self._page(kind, ref),
            licence=str(licence) if licence else _licence_from_tags(tags),
            task=_task_from(item),
            tags=_plain_tags(tags),
            downloads=item.get("downloads"),
            likes=item.get("likes"),
            gated=bool(item.get("gated")),
            updated=item.get("lastModified") or item.get("createdAt"),
        )

    def search(
        self, query: str, kind: Kind, limit: int, task: str | None = None
    ) -> list[CatalogEntry]:
        params: dict[str, Any] = {
            "search": query,
            "limit": limit,
            "sort": "downloads",
            "direction": -1,
        }
        if task:
            params["pipeline_tag" if kind == "model" else "task_categories"] = task
        items = get_json(
            self.client,
            self._api(kind),
            source=self.name,
            params=params,
            headers=self.auth_headers(self._api(kind)),
        )
        return [self._entry(kind, item) for item in items if isinstance(item, dict)]

    def describe(self, kind: Kind, ref: str) -> SourceItem:
        if not valid_ref(ref):
            raise ItemNotFoundError("not a Hugging Face repository id", ref=ref)
        url = f"{self._api(kind)}/{quote(ref, safe='/')}"
        info = get_json(self.client, url, source=self.name, headers=self.auth_headers(url))
        sha = str(info.get("sha") or "")
        if not _SHA.match(sha):
            raise ItemNotFoundError("the repository reported no revision", ref=ref)
        entry = self._entry(kind, info)
        tree_url = f"{url}/tree/{sha}"
        tree = get_json(
            self.client,
            tree_url,
            source=self.name,
            params={"recursive": "true"},
            headers=self.auth_headers(tree_url),
        )
        prefix = f"{BASE}/{ref}" if kind == "model" else f"{BASE}/datasets/{ref}"
        files = []
        for node in tree:
            if not isinstance(node, dict) or node.get("type") != "file":
                continue
            path = str(node["path"])
            lfs = node.get("lfs") or {}
            size = lfs.get("size") if isinstance(lfs, dict) else None
            files.append(
                RemoteFile(
                    path=path,
                    url=f"{prefix}/resolve/{sha}/{quote(path)}",
                    size=int(size if size is not None else node.get("size") or 0),
                )
            )
        entry.size_bytes = sum(f.size or 0 for f in files)
        return SourceItem(
            entry=entry,
            revision=sha,
            files=files,
            extra={"library": info.get("library_name"), "gated": entry.gated},
        )
