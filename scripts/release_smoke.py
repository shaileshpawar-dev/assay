"""Release control end to end, through the documented CLI (docs/hallmarks.md).

Needs a model already trained, hallmarked and deployed -- ``make demo-fast``
or the CI smoke job does that first. Then, against the same state:

1. the model's newest valid hallmark verifies: signature, record and every
   dependency;
2. the example prompt and golden set are registered, the prompt gets its
   production hallmark from the gate, and its route is promoted to it;
3. the route is invoked through the stub upstream -- an echo, never a
   language model -- and the answer must hold to the prompt's output schema;
4. an edited prompt gets its own hallmark and goes live as a 20% canary: a
   split key that lands on it is answered by the edited version;
5. the canary's hallmark is revoked, and the same key is answered by the
   first version again; the canary was withdrawn, not rolled back past, so
   the route's current and previous hallmarks are as they were;
6. the audit chain verifies, and a staleness sweep finds nothing to change.

Every step runs the CLI command a reader would type, so this proves the
commands work, not only the services behind them. It stops at the first
failure and exits non-zero.

    python scripts/release_smoke.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assay.llmops.stub_upstream import StubUpstream
from assay.release.invoke import pick

HALLMARK = re.compile(r"hm_[0-9a-f]{32}")
ANSWERED_BY = re.compile(r'"hallmark_id": "(hm_[0-9a-f]{32})"')
# Whether the answer holds to the prompt's output schema: invoke says so
# rather than hiding an answer that does not.
HOLDS = re.compile(r'"valid": (true|false)')
VERSION = re.compile(r"version (\d+)")
PROMPT = ("support-summary", "examples/prompts/support-summary.yaml")
GOLDEN = ("support-triage", "examples/golden_sets/support-triage/manifest.yaml")
ROUTE = "support/summary"
CANARY_SHARE = 20.0
# The canary's edit: one instruction, visible in what the stub echoes back.
EDIT = (
    "Summarise the ticket below for the triage queue.",
    "Summarise the ticket below for the triage queue in one sentence.",
)


class SmokeFailed(RuntimeError):
    pass


def run(env: dict[str, str], *args: str) -> str:
    """One CLI command; its output is echoed, and a non-zero exit stops the run."""
    command = [sys.executable, "-m", "assay.cli", *args]
    print(f"\n$ assay {' '.join(args)}", flush=True)
    done = subprocess.run(  # noqa: S603 - our own CLI, with arguments built here
        command, cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )
    out = done.stdout + done.stderr
    print(out.rstrip(), flush=True)
    if done.returncode != 0:
        raise SmokeFailed(f"`assay {' '.join(args)}` exited {done.returncode}")
    return out


def first(pattern: re.Pattern[str], text: str, what: str) -> str:
    found = pattern.search(text)
    if found is None:
        raise SmokeFailed(f"no {what} in the output above")
    return found.group(1) if pattern.groups else found.group(0)


def issue(env: dict[str, str], prompt_file: str) -> str:
    """Register a prompt version; the gate issues its production hallmark."""
    registered = run(env, "artifacts", "register", "prompt", PROMPT[0], prompt_file)
    version = first(VERSION, registered, "prompt version")
    granted = run(
        env,
        "hallmarks",
        "request",
        "prompt",
        PROMPT[0],
        version,
        "--stage",
        "production",
        "--golden-set",
        GOLDEN[0],
    )
    hallmark = first(HALLMARK, granted, "prompt hallmark")
    run(env, "hallmarks", "verify", hallmark)
    return hallmark


def invoke(env: dict[str, str], key: str) -> tuple[str, str]:
    """Call the route as a caller would: the hallmark that answered, and the output."""
    out = run(
        env, "routes", "invoke", ROUTE, "--var", "ticket_text=I was billed twice", "--key", key
    )
    if first(HOLDS, out, "output check") != "true":
        raise SmokeFailed(
            f"the answer for key {key} does not hold to the prompt's output schema"
        )
    return first(ANSWERED_BY, out, "answering hallmark"), out


def edited_prompt(directory: Path) -> str:
    text = (ROOT / PROMPT[1]).read_text(encoding="utf-8")
    if EDIT[0] not in text:
        raise SmokeFailed(f"{PROMPT[1]} no longer holds the line the canary edits")
    path = directory / "support-summary-edited.yaml"
    path.write_text(text.replace(EDIT[0], EDIT[1]), encoding="utf-8")
    return str(path)


def placed(env: dict[str, str]) -> tuple[str | None, str | None]:
    """The route's current and previous hallmarks, as `routes show` reports them."""
    out = run(env, "--json", "routes", "show", ROUTE, "--history", "1")
    if "{" not in out:
        raise SmokeFailed("no route in the output above")
    shown, _ = json.JSONDecoder().raw_decode(out[out.index("{") :])
    return shown["route"]["current"], shown["route"]["previous"]


def canary_key(traffic: dict[str, float], canary: str) -> str:
    """A split key that lands on the canary, found the way the route places keys."""
    for i in range(10_000):
        key = f"smoke-{i}"
        if pick(traffic, ROUTE, key) == canary:
            return key
    raise SmokeFailed("no split key lands on the canary")


def smoke(port: int) -> None:
    with StubUpstream(port=port) as stub:
        env = {
            **os.environ,
            "ASSAY_LOG_LEVEL": "WARNING",
            "ASSAY_INVOKE__ENDPOINTS__STUB__BASE_URL": stub.base_url,
            "ASSAY_INVOKE__ENDPOINTS__STUB__MODEL": "stub-model",
            "ASSAY_INVOKE__DEFAULT_ENDPOINT": "stub",
        }
        # 1. The model.
        listed = run(env, "hallmarks", "list", "--kind", "model", "--status", "valid")
        run(env, "hallmarks", "verify", first(HALLMARK, listed, "valid model hallmark"))

        # 2-3. A prompt route, live under its hallmark, answering through the stub.
        run(env, "artifacts", "register", "golden_set", *GOLDEN)
        primary = issue(env, PROMPT[1])
        run(env, "routes", "promote", ROUTE, primary, "--reason", "release smoke")
        answered, _ = invoke(env, "smoke-first")
        if answered != primary or not stub.calls:
            raise SmokeFailed(
                f"the route should be answered by {primary}, through the upstream"
            )
        run(env, "routes", "resolve", ROUTE, "smoke-first")

        # 4. An edited prompt as a canary.
        with tempfile.TemporaryDirectory() as directory:
            canary = issue(env, edited_prompt(Path(directory)))
        run(
            env,
            "routes",
            "promote",
            ROUTE,
            canary,
            "--strategy",
            "canary",
            "--weight",
            f"{CANARY_SHARE:g}",
            "--reason",
            "release smoke: canary",
        )
        before = placed(env)
        key = canary_key({primary: 100.0 - CANARY_SHARE, canary: CANARY_SHARE}, canary)
        answered, output = invoke(env, key)
        if answered != canary or EDIT[1] not in output:
            raise SmokeFailed(f"key {key} should be answered by the canary's edited prompt")

        # 5. Withdraw it: its callers go back to the first version.
        run(
            env,
            "hallmarks",
            "revoke",
            canary,
            "--reason",
            "release smoke: withdraw the canary",
        )
        answered, _ = invoke(env, key)
        if answered != primary:
            raise SmokeFailed(
                f"after the revocation, key {key} should be answered by {primary}"
            )
        # Withdrawn, not rolled back: the route did not move past its current.
        if placed(env) != before:
            raise SmokeFailed(
                f"withdrawing the canary should leave current and previous as {before}"
            )
        run(env, "routes", "show", ROUTE, "--history", "4")

        # 6. The record of all of it.
        run(env, "audit", "verify")
        run(env, "release", "sweep", "--dry-run")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--port", type=int, default=0, help="the stub upstream's port (default: any free one)"
    )
    args = parser.parse_args(argv)
    try:
        smoke(args.port)
    except SmokeFailed as exc:
        print(f"\nrelease smoke FAILED: {exc}", file=sys.stderr)
        return 1
    print(
        "\nrelease smoke passed: hallmarks, a prompt route, a canary, a revocation,"
        " the audit chain and a sweep"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
