"""Licence classes for imported models and datasets.

Sources spell licences many ways: Hugging Face uses SPDX-like ids
(``apache-2.0``, ``cc-by-nc-4.0``, ``llama3.1``), Kaggle uses display names
(``Attribution 4.0 International (CC BY 4.0)``, ``CC BY-NC-SA 4.0``), OpenML
free text (``Public``, ``CC0``). Each is reduced to one of six classes, and the
hub's policy (``hub.allowed_licence_classes``) says which an engineer may
import without an approver's recorded exception.

The classification errs towards caution: anything not recognised is
``unknown``, and a licence that both allows reuse and restricts it (``CC BY-NC``)
takes the restriction.
"""

from __future__ import annotations

import re
from typing import Literal

LicenceClass = Literal[
    "permissive",  # reuse, modify, redistribute, commercial use: MIT, Apache, CC BY, CC0
    "share_alike",  # as permissive, but derivatives keep the licence: GPL, CC BY-SA, ODbL
    "restricted_use",  # use-based restrictions or acceptance gates: Llama, Gemma, OpenRAIL
    "non_commercial",  # no commercial use: CC BY-NC
    "no_derivatives",  # no modified versions: CC BY-ND
    "unknown",  # unstated, "other", or a licence not recognised
]

LICENCE_CLASSES: tuple[LicenceClass, ...] = (
    "permissive",
    "share_alike",
    "restricted_use",
    "non_commercial",
    "no_derivatives",
    "unknown",
)

_UNKNOWN = {"", "other", "unknown", "none", "null", "n/a", "unspecified", "see-description"}

_RESTRICTED = (
    "llama",
    "gemma",
    "openrail",
    "bigscience",
    "bigcode",
    "deepseek",
    "qwen-research",
    "falcon",
    "mistral-research",
    "creativeml",
    "health-ai-developer",
)

_PERMISSIVE = (
    "mit",
    "apache",
    "bsd",
    "isc",
    "zlib",
    "unlicense",
    "cc0",
    "pddl",
    "public-domain",
    "publicdomain",
    "public",
    "u.s.-government-works",
    "us-government",
    "cdla-permissive",
    "permissive",
    "odc-by",
    "afl",
    "artistic",
    "wtfpl",
    "bsl-1.0",
    "ecl",
    "postgresql",
    "python",
)

_SHARE_ALIKE = (
    "gpl",
    "lgpl",
    "agpl",
    "odbl",
    "mpl",
    "epl",
    "cddl",
    "cdla-sharing",
    "eupl",
    "osl",
)


def _normalise(name: str) -> str:
    text = name.strip().lower()
    text = text.replace("_", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"[()\[\],:;]", " ", text)
    return re.sub(r"\s+", "-", text).strip("-")


def _tokens(text: str) -> set[str]:
    return set(re.split(r"[-./]+", text)) - {""}


def classify_licence(name: str | None) -> LicenceClass:
    """The class of a licence, from whatever name the source gave it."""
    if name is None:
        return "unknown"
    text = _normalise(name)
    if text in _UNKNOWN or text.startswith("other"):
        return "unknown"
    tokens = _tokens(text)

    # Use-restricted model licences (OpenRAIL, Llama) before Creative Commons:
    # "creativeml-openrail" would otherwise read as a CC licence.
    if any(text.startswith(prefix) or prefix in tokens for prefix in _RESTRICTED):
        return "restricted_use"
    # Restrictions first: CC BY-NC-SA is non-commercial before it is share-alike.
    creative = (
        "cc" in tokens or text.startswith("cc") or "attribution" in text or "creative" in text
    )
    if creative or "noncommercial" in text or "non-commercial" in text:
        if "nc" in tokens or "noncommercial" in text or "non-commercial" in text:
            return "non_commercial"
        if "nd" in tokens or "noderivatives" in text or "no-derivatives" in text:
            return "no_derivatives"
        if "sa" in tokens or "sharealike" in text or "share-alike" in text:
            return "share_alike"
        if "cc0" in text or "zero" in tokens or "by" in tokens or "attribution" in text:
            return "permissive"
        return "unknown"
    if "research" in tokens or "academic" in tokens:
        return "non_commercial"
    # "lgpl" before "gpl" does not matter: both are share-alike.
    if any(text.startswith(prefix) for prefix in _SHARE_ALIKE) or "database" in tokens:
        return "share_alike"
    if any(text.startswith(prefix) or prefix in tokens for prefix in _PERMISSIVE):
        return "permissive"
    return "unknown"
