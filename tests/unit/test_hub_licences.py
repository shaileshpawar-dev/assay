"""Licence names from every source reduce to the right class (docs/hub.md, H3)."""

from __future__ import annotations

import pytest

from assay.hub.licences import classify_licence


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # Hugging Face ids
        ("mit", "permissive"),
        ("apache-2.0", "permissive"),
        ("bsd-3-clause", "permissive"),
        ("cc-by-4.0", "permissive"),
        ("cc0-1.0", "permissive"),
        ("cc-by-sa-4.0", "share_alike"),
        ("gpl-3.0", "share_alike"),
        ("odbl", "share_alike"),
        ("cc-by-nc-4.0", "non_commercial"),
        ("cc-by-nc-sa-4.0", "non_commercial"),
        ("cc-by-nd-4.0", "no_derivatives"),
        ("llama3.1", "restricted_use"),
        ("gemma", "restricted_use"),
        ("openrail++", "restricted_use"),
        ("creativeml-openrail-m", "restricted_use"),
        ("other", "unknown"),
        ("cc", "unknown"),
        # Kaggle display names
        ("CC0: Public Domain", "permissive"),
        ("Attribution 4.0 International (CC BY 4.0)", "permissive"),
        ("CC BY-NC-SA 4.0", "non_commercial"),
        ("CC BY-SA 4.0", "share_alike"),
        ("Database: Open Database, Contents: Database Contents", "share_alike"),
        ("Apache 2.0", "permissive"),
        ("GPL 2", "share_alike"),
        (
            "Community Data License Agreement \u2013 Permissive \u2013 Version 1.0",
            "permissive",
        ),
        ("U.S. Government Works", "permissive"),
        ("World Bank Dataset Terms of Use", "unknown"),
        ("unknown", "unknown"),
        ("Other (specified in description)", "unknown"),
        # OpenML
        ("Public", "permissive"),
        ("CC0", "permissive"),
        # Absent
        (None, "unknown"),
        ("", "unknown"),
    ],
)
def test_classify(name, expected):
    assert classify_licence(name) == expected


def test_a_restriction_outranks_a_permission():
    # CC BY-NC grants attribution-style reuse, but not commercial reuse.
    assert classify_licence("cc-by-nc-4.0") != "permissive"
    assert classify_licence("research-only") == "non_commercial"
