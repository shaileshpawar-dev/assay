"""Real models on real labels, on this machine: does a local model grade search
relevance as people do, and does a better-written prompt beat a terse one?

Needs the samples of ``scripts/esci_labels.py`` and Ollama with both models.
Slow on a CPU: run it with few items first.

    python -m scripts.esci_evidence D:/dev/data/esci/samples --out reports/esci.json
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

from scripts.release_demo import ROOT, _environment

LOCALES = ("en", "ja")
ROUTE = "search/relevance"
DEFINITIONS = """\
Grade how well the product answers the shopping search.

3 = exact: it is what was searched for and meets every stated requirement
2 = substitute: not quite what was asked, but it could be used instead
1 = complement: it does not answer the search, but goes with an item that does
0 = irrelevant: it is none of these

"""
TERSE = "Rate the relevance of the product to the query from 0 to 3.\n\n"
ITEM = 'Query: {{ query }}\nProduct: {{ product }}\n\nReply with JSON only: {"grade": <0-3>}'


def _read(path: Path, limit: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    return rows[:: max(1, len(rows) // limit)][:limit]


def _prompt(text: str) -> dict[str, Any]:
    strings = {"type": "string", "minLength": 1, "maxLength": 1000}
    return {
        "template": text + ITEM,
        "variables": {
            "type": "object",
            "properties": {"query": strings, "product": strings},
            "required": ["query", "product"],
            "additionalProperties": False,
        },
        "output_schema": {
            "type": "object",
            "properties": {"grade": {"type": "integer", "enum": [0, 1, 2, 3]}},
            "required": ["grade"],
        },
        "parameters": {"temperature": 0, "max_tokens": 40},
        "target_route": ROUTE,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("samples", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default="llama3.2:3b", help="answers the prompts")
    parser.add_argument("--judge", default="qwen2.5:3b")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--limit", type=int, default=160, help="items per locale and file")
    args = parser.parse_args()
    (ROOT / "artifacts").mkdir(exist_ok=True)
    _environment(Path(tempfile.mkdtemp(prefix="esci-", dir=ROOT / "artifacts")))

    import httpx
    import yaml
    from fastapi.testclient import TestClient

    from assay.api.main import create_app
    from assay.core.config import InvokeEndpoint, reload_settings
    from assay.golden.judges import JudgeCalibrations, calibrate, score
    from assay.golden.prompt_eval import evaluate_prompt
    from assay.llmops.online_judge import completer, load_judge

    settings = reload_settings()
    settings.paths.ensure()
    for name, model in (("answers", args.model), ("judge", args.judge)):
        settings.invoke.endpoints[name] = InvokeEndpoint(
            base_url=args.ollama, model=model, stream=False, timeout_seconds=300
        )
    settings.invoke.default_endpoint = "answers"
    min_kappa = 0.6
    report: dict[str, Any] = {
        "data": "ESCI test split, four grades in equal numbers",
        "machine": f"{platform.system()} CPU only",
        "judge_model": args.judge,
        "answer_model": args.model,
        "calibrations": {},
        "prompts": {},
    }

    with TestClient(create_app(settings)) as api:

        def post(path: str, body: dict[str, Any]) -> httpx.Response:
            return api.post(f"/api/v1{path}", json=body)

        spec = yaml.safe_load(
            (ROOT / "examples/judges/esci-relevance.yaml").read_text("utf-8")
        )
        post(
            "/artifacts/judge", {"name": "esci-relevance", "content": spec}
        ).raise_for_status()
        judge, endpoint_name, endpoint = load_judge("esci-relevance", settings)
        with httpx.Client() as client:
            ask = completer(endpoint_name, endpoint, client)
            for locale in LOCALES:
                rows = _read(args.samples / f"judge-{locale}.jsonl", args.limit)
                kept, judged, began = [], [], time.perf_counter()
                for row in rows:
                    try:
                        judged.append(score(judge, ask, row["input"], row["output"])[0])
                        kept.append(row)
                    except ValueError:
                        continue
                calibration = calibrate(
                    judge,
                    judged,
                    [r["human"] for r in kept],
                    locale=locale,
                    lengths=[len(r["output"]) for r in kept],
                    candidate_family=args.model.split(":")[0],
                )
                JudgeCalibrations().record(calibration)
                report["calibrations"][locale] = {
                    **calibration.as_dict(),
                    "unreadable": len(rows) - len(kept),
                    "seconds_per_item": (time.perf_counter() - began) / len(rows),
                    "may_gate": calibration.kappa_lower >= min_kappa,
                }
                print(
                    f"judge {locale}: kappa {calibration.kappa:.3f} on {len(kept)}", flush=True
                )

        text = {"type": "string", "minLength": 1}
        fields = {"type": "object", "additionalProperties": False}

        def items(kind: str, limit: int) -> list[dict[str, Any]]:
            return [
                row
                for locale in LOCALES
                for row in _read(args.samples / f"{kind}-{locale}.jsonl", limit)
            ]

        def labelled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "id": r["id"],
                    "language": r["id"][:2],
                    "input": {"query": r["input"], "product": r["output"]},
                    "expected": {"grade": r["human"]},
                }
                for r in rows
            ]

        others = labelled(items("judge", args.limit))
        golden = {
            "item_schema": {
                **fields,
                "properties": {
                    "id": text,
                    "language": {"type": "string", "enum": list(LOCALES)},
                    "input": {
                        **fields,
                        "properties": {"query": text, "product": text},
                        "required": ["query", "product"],
                    },
                    "expected": {
                        **fields,
                        "properties": {"grade": {"type": "integer"}},
                        "required": ["grade"],
                    },
                },
                "required": ["id", "language", "input", "expected"],
            },
            "provenance": {
                "source": "ESCI, Shopping Queries Dataset (amazon-science/esci-data)",
                "method": "People's E/S/C/I grades as 3/2/1/0; test split, one item a query",
                "collected": "2022-06",
            },
            "licence": "Apache-2.0",
            "languages": list(LOCALES),
            "splits": {
                "calibration": others[::2],
                "anchor": others[1::2],
                "eval": items("eval", args.limit),
            },
        }
        post("/artifacts/golden_set", {"name": "esci", "content": golden}).raise_for_status()
        active = api.get("/api/v1/policies").json()["active"]["content"]
        active["prompts"]["evaluation"] = {"rule": "superiority", "min_effect": 0.0}
        post("/policies", {"name": "default", "policy": json.dumps(active)}).raise_for_status()

        def register(words: str) -> int:
            made = post(
                "/artifacts/prompt", {"name": "esci-relevance", "content": _prompt(words)}
            )
            return int(made.raise_for_status().json()["version"])

        def hallmark(version: int) -> httpx.Response:
            return post(
                "/hallmarks",
                {
                    "kind": "prompt",
                    "name": "esci-relevance",
                    "version": version,
                    "stage": "production",
                    "golden_set": "esci",
                },
            )

        first = hallmark(register(TERSE)).raise_for_status().json()["id"]
        post(f"/routes/{ROUTE}/promote", {"hallmark_id": first}).raise_for_status()
        version, began = register(DEFINITIONS), time.perf_counter()
        # One at a time: Ollama answers one call at a time on this machine.
        ran = evaluate_prompt(
            "esci-relevance",
            version,
            "esci",
            actor="evidence",
            settings=settings,
            concurrency=1,
        )
        decided = hallmark(version)
        body = decided.json()
        checks = body.get("checks") or body.get("error", {}).get("details", {}).get(
            "failed_checks"
        )
        quality = next((c for c in checks or [] if c["name"] == "golden_quality"), body)
        report["prompts"] = {
            "incumbent": "one terse line",
            "candidate": "the four grades defined",
            "items": ran["items"],
            "hallmark": "granted" if decided.is_success else "refused",
            "golden_quality": quality,
            "seconds": time.perf_counter() - began,
        }
        print(f"prompt: {report['prompts']['hallmark']}  {quality.get('detail')}", flush=True)

    text_out = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text_out, encoding="utf-8", newline="\n")
    else:
        print(text_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
