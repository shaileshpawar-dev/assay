"""What every hub source provides: search, describe and download.

A source never decides what is safe or allowed; it reports what exists. The
importer applies the hub's licence policy and file rules to what a source
describes, so each rule lives in one place and every source is held to it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from assay.core.exceptions import AssayError
from assay.hub.licences import LicenceClass, classify_licence

Kind = Literal["model", "dataset"]
KINDS: tuple[Kind, ...] = ("model", "dataset")

# A generic client name: requests carry no detail about who runs Assay.
USER_AGENT = "assay-hub/1.0"


class SourceNotConfiguredError(AssayError):
    code = "source_not_configured"
    http_status = 409


class SourceUnavailableError(AssayError):
    code = "source_unavailable"
    http_status = 502


class ItemNotFoundError(AssayError):
    code = "hub_item_not_found"
    http_status = 404


class DownloadTooLargeError(AssayError):
    code = "download_too_large"
    http_status = 422


@dataclass
class CatalogEntry:
    """One search result."""

    source: str
    kind: Kind
    ref: str
    title: str
    url: str
    licence: str | None = None
    licence_class: LicenceClass = "unknown"
    task: str | None = None
    tags: list[str] = field(default_factory=list)
    downloads: int | None = None
    likes: int | None = None
    size_bytes: int | None = None
    gated: bool = False
    updated: str | None = None

    def __post_init__(self) -> None:
        self.licence_class = classify_licence(self.licence)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RemoteFile:
    path: str
    url: str
    size: int | None = None
    # When set the file unpacks into the import directory instead of landing in it.
    archive: bool = False


@dataclass
class SourceItem:
    """Everything needed to import one item at one exact revision."""

    entry: CatalogEntry
    revision: str
    files: list[RemoteFile]
    # Extra detail kept with the import record (default target column, ...).
    extra: dict[str, Any] = field(default_factory=dict)


class Source(Protocol):
    name: str
    kinds: tuple[Kind, ...]
    client: httpx.Client

    def configured(self) -> bool: ...

    def search(
        self, query: str, kind: Kind, limit: int, task: str | None = None
    ) -> list[CatalogEntry]: ...

    def describe(self, kind: Kind, ref: str) -> SourceItem: ...

    def auth_headers(self, url: str) -> dict[str, str]: ...


def make_client(timeout: float, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """An HTTP client for one source.

    Redirects are followed: Hugging Face and Kaggle hand downloads to a storage
    host. httpx drops the Authorization header when a redirect leaves the
    original host, so a token is never sent to the storage host.
    """
    return httpx.Client(
        timeout=httpx.Timeout(timeout, read=max(timeout, 120.0)),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
        transport=transport,
    )


def get_json(
    client: httpx.Client,
    url: str,
    *,
    source: str,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> Any:
    try:
        response = client.get(url, params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise SourceUnavailableError(f"{source} could not be reached", source=source) from exc
    if response.status_code == 404:
        raise ItemNotFoundError(f"{source} has no such item", source=source)
    if response.status_code in (401, 403):
        raise SourceNotConfiguredError(
            f"{source} refused the request: the item may be gated, or the credentials "
            "are missing or lack access",
            source=source,
            status=response.status_code,
        )
    if response.status_code >= 400:
        raise SourceUnavailableError(
            f"{source} answered {response.status_code}",
            source=source,
            status=response.status_code,
        )
    try:
        return response.json()
    except ValueError as exc:
        raise SourceUnavailableError(f"{source} sent a reply that is not JSON") from exc


def download(
    client: httpx.Client,
    url: str,
    target: Path,
    *,
    max_bytes: int,
    headers: Mapping[str, str] | None = None,
    checkpoint: Any = None,
) -> tuple[int, str]:
    """Stream ``url`` to ``target``; returns (bytes, sha256).

    The cap is enforced on bytes received, not on any size the server
    declares, and a partial file never survives a failure.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    size = 0
    try:
        with client.stream("GET", url, headers=headers) as response:
            if response.status_code in (401, 403):
                raise SourceNotConfiguredError(
                    "the source refused the download: accept the item's terms on its "
                    "site, or check the credentials",
                    status=response.status_code,
                )
            if response.status_code >= 400:
                raise SourceUnavailableError(
                    f"download failed with {response.status_code}", status=response.status_code
                )
            with partial.open("wb") as sink:
                for chunk in response.iter_bytes(1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise DownloadTooLargeError(
                            f"download passed the {max_bytes} byte limit", limit=max_bytes
                        )
                    digest.update(chunk)
                    sink.write(chunk)
                    if checkpoint is not None:
                        checkpoint()
        partial.replace(target)
    except httpx.HTTPError as exc:
        raise SourceUnavailableError("the download was interrupted") from exc
    finally:
        partial.unlink(missing_ok=True)
    return size, digest.hexdigest()
