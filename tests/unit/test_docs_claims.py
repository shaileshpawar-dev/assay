"""The README may only claim what the code and configuration actually do.

In October the README said "API-key auth on every write" while authentication
had been removed, and "no upload of arbitrary model files" while an upload
endpoint existed. Each test here pins one claim to the thing that makes it true,
so the next drift fails CI instead of reaching a reader.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from assay.api.security import ROLES
from assay.core.config import SecurityConfig

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
DOCS = {"README.md": README, "docs/ROADMAP.md": (ROOT / "docs/ROADMAP.md").read_text("utf-8")}


def _profile(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def test_every_relative_link_resolves():
    broken = []
    for doc, text in DOCS.items():
        base = (ROOT / doc).parent
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            path = target.split("#", 1)[0]
            if path and not (base / path).exists():
                broken.append(f"{doc}: {target}")
    assert not broken, broken


def test_the_production_auth_claim_matches_the_profile():
    assert "production requires an API key for every write" in README
    assert _profile("production")["security"]["auth_backend"] == "api_key"
    assert "Development runs without auth" in README
    assert _profile("development")["security"]["auth_backend"] == "none"


def test_the_roles_the_readme_names_are_the_roles_the_code_enforces():
    for role in ROLES:
        assert role in README, f"README does not mention the {role} role"
    assert ROLES == ("viewer", "engineer", "approver")
    # ...and roles are not also listed as missing.
    not_implemented = README.split("### Not implemented", 1)[1].split("\n---", 1)[0]
    assert "RBAC" not in not_implemented and "roles" not in not_implemented


def test_upload_is_off_by_default_as_claimed():
    assert "off by default" in README
    assert SecurityConfig().allow_model_upload is False
    assert _profile("production")["security"]["allow_model_upload"] is False


def test_no_live_url_for_the_decommissioned_aws_deployment():
    assert "elb.amazonaws.com" not in README
    assert "decommissioned" in README


def test_local_is_the_only_place_it_runs_until_aws():
    # Decided 2026-12-05: Assay runs locally until it is deployed to AWS later.
    assert "runs locally" in README
    for doc in ("README.md", "DEMO_SCRIPT.md"):
        assert "railway" not in (ROOT / doc).read_text(encoding="utf-8").lower(), doc


def test_the_old_name_appears_only_as_history_or_compatibility():
    stale_paths = re.findall(r"(?<![\w./-])app/", README)
    assert not stale_paths, "README still points at the pre-rename app/ package"
    for line in README.splitlines():
        if "FMOPS_" in line:
            assert "still work for one" in line or "pre-rename" in line, line
