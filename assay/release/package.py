"""Downloadable model packages that verify without Assay (docs/zoo.md).

A package is a zip holding the model file, a model card, and everything needed
to check, offline, that the file is the one a hallmark approved:

    model file --sha256--> artifact record --digest--> hallmark body --Ed25519--> public key

``verify.py`` in the package walks that chain with the Python standard library
and ``cryptography``. Nothing in the chain is taken on trust from the package
itself except the public key, which a careful user compares with the one their
Assay publishes at ``/api/v1/hallmarks/keys``.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

from assay.core.digest import CANONICAL_VERSION, DIGEST_PREFIX, canonical_json
from assay.core.exceptions import AssayError
from assay.core.signing import ALGORITHM, MESSAGE_PREFIX
from assay.core.utils import utcnow_iso

PACKAGE_FORMAT = "assay-model-package/1"


class PackageUnavailableError(AssayError):
    code = "package_unavailable"
    http_status = 409


def build_model_package(name: str, version: int) -> tuple[str, bytes]:
    """(file name, zip bytes) for one model version."""
    from assay.core.signing import get_keyring
    from assay.deployment.model_cache import get_model_cache
    from assay.registry.artifacts import ArtifactKind, ArtifactRepository
    from assay.registry.factory import get_registry
    from assay.release.hallmarks import HallmarkStatus, get_hallmark_store

    model_version = get_registry().get(name, version)
    record = ArtifactRepository().find(ArtifactKind.MODEL, name, version)
    if record is None or not record.verify():
        raise PackageUnavailableError(
            "this version has no verified artifact record, so a package could not be "
            "checked against anything",
            model=name,
            version=version,
        )
    # The same fetch serving uses, and the same check: the bytes must hash to
    # the record before they are handed out.
    cache = get_model_cache()
    path: Path = cache._materialise(model_version)
    cache._check_file(model_version, path)
    file_name = "model.onnx.zip" if path.name.endswith(".onnx.zip") else path.name

    hallmarks = [
        h
        for h in get_hallmark_store().recent(
            limit=50, kind="model", name=name, version=version
        )
        if h.status is HallmarkStatus.VALID and h.signed
    ]
    # The production hallmark if there is one, else the newest.
    hallmarks.sort(
        key=lambda h: (h.scope.stage == "production", h.issued_at or ""), reverse=True
    )
    hallmark = hallmarks[0] if hallmarks else None

    record_bytes = canonical_json(record.content)
    evidence: dict[str, Any] = {
        "format": PACKAGE_FORMAT,
        "model": {"name": name, "version": version, "file": file_name},
        "artifact_record": {
            "kind": record.kind.value,
            "digest": record.digest,
            "domain_prefix": f"assay/{record.kind.value}/{CANONICAL_VERSION}\n",
            "file": "evidence/artifact_record.json",
        },
        "hallmark": (
            {
                "id": hallmark.id,
                "stage": hallmark.scope.stage,
                "key_id": hallmark.key_id,
                "signature": hallmark.signature,
                "message_prefix": MESSAGE_PREFIX.decode("ascii"),
                "file": "evidence/hallmark_body.json",
            }
            if hallmark
            else None
        ),
        "public_keys": [k for k in get_keyring().public_keys() if k["algorithm"] == ALGORITHM],
        "packaged_at": utcnow_iso(),
    }

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        # Weights barely compress; storing them keeps the download fast to build.
        archive.write(path, f"model/{file_name}", compress_type=zipfile.ZIP_STORED)
        archive.writestr("evidence/artifact_record.json", record_bytes)
        if hallmark is not None:
            archive.writestr("evidence/hallmark_body.json", hallmark._row["body"])
        archive.writestr("evidence/package.json", json.dumps(evidence, indent=2))
        archive.writestr(
            "MODEL_CARD.md", model_card(model_version, record, hallmark, file_name)
        )
        archive.writestr("verify.py", VERIFY_SCRIPT)
    return f"{name}-v{version}.zip", buffer.getvalue()


def model_card(model_version: Any, record: Any, hallmark: Any, file_name: str) -> str:
    params = model_version.params or {}
    metrics = model_version.metrics or {}
    signature = model_version.signature or {}
    pretrained = bool(params.get("pretrained"))
    lines = [
        f"# {model_version.name} v{model_version.version}",
        "",
        model_version.description or "",
        "",
        "## Release",
        "",
        f"- Stage when packaged: {getattr(model_version.stage, 'value', model_version.stage)}",
        (
            f"- Hallmark: `{hallmark.id}` ({hallmark.scope.stage}), issued {hallmark.issued_at}"
            if hallmark
            else "- Hallmark: none valid. This version is not approved for any stage."
        ),
        f"- Artifact digest: `{record.digest}`",
        f"- File: `model/{file_name}`, SHA-256 `{record.content.get('artifact_sha256')}`",
        "",
        "Check all of it with `python verify.py` (needs the `cryptography` package).",
        "",
        "## Origin",
        "",
    ]
    if pretrained:
        lines += [
            f"- Pretrained, imported from {params.get('source')} `{params.get('ref')}` "
            f"at revision `{params.get('revision')}`",
            "- Evaluated by Assay, not trained or fine-tuned by it",
        ]
    else:
        lines.append(f"- Trained by Assay: `{model_version.algorithm}`")
    lines += [
        f"- Data: dataset version `{model_version.dataset_version}` "
        f"(content hash `{model_version.dataset_hash}`)",
        "",
        "## Measured",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key in (
        "roc_auc",
        "f1",
        "accuracy",
        "precision",
        "recall",
        "inference_latency_p95_ms",
    ):
        if metrics.get(key) is not None:
            lines.append(f"| {key} | {float(metrics[key]):.4f} |")
    lines += [
        "",
        f"Decision threshold: {params.get('threshold', 0.5)}. "
        f"Positive class: `{(signature.get('class_labels') or ['', '?'])[1]}`.",
        "",
        "## Input",
        "",
    ]
    for feature in signature.get("features", []):
        lines.append(f"- `{feature['name']}` ({feature['kind']})")
    lines += ["", "## Using it", ""]
    if file_name.endswith(".onnx.zip"):
        lines += [
            "An ONNX graph, its `tokenizer.json` and a manifest. Run it with",
            "`onnxruntime` and `tokenizers`; `assay_package.json` names the text",
            "column, the output index of the positive class and whether the head is",
            "multi-label. No code is loaded from the package.",
        ]
    else:
        lines += [
            "A scikit-learn pipeline saved with joblib. Loading a joblib file runs",
            "code, so load it only after `verify.py` passes, and only from a source",
            "you trust: `joblib.load('model/model.joblib')`, then `predict_proba` on a",
            "DataFrame with the columns above.",
        ]
    return "\n".join(lines) + "\n"


VERIFY_SCRIPT = '''"""Verify this Assay model package offline.

    python verify.py

Checks that the model file is the one the hallmark approved:
model file -> artifact record -> hallmark body -> Ed25519 signature.
Compare the public key it prints with your Assay's /api/v1/hallmarks/keys.
"""

import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    evidence = json.loads((ROOT / "evidence" / "package.json").read_text("utf-8"))
    model = evidence["model"]
    failures = []

    record_bytes = (ROOT / evidence["artifact_record"]["file"]).read_bytes()
    record = json.loads(record_bytes)
    actual = sha256_file(ROOT / "model" / model["file"])
    if actual != record.get("artifact_sha256"):
        failures.append("the model file does not hash to its artifact record")
    print(f"model file sha256    {actual}")

    prefix = evidence["artifact_record"]["domain_prefix"].encode("ascii")
    record_digest = "PREFIX" + hashlib.sha256(prefix + record_bytes).hexdigest()
    if record_digest != evidence["artifact_record"]["digest"]:
        failures.append("the artifact record does not produce its digest")
    print(f"artifact digest      {record_digest}")

    mark = evidence.get("hallmark")
    if mark is None:
        print("hallmark             NONE: this version was not approved for any stage")
        failures.append("no hallmark")
    else:
        body_text = (ROOT / mark["file"]).read_text("utf-8")
        body = json.loads(body_text)
        artifact = body.get("artifact", {})
        if artifact.get("digest") != record_digest:
            failures.append("the hallmark names a different artifact")
        if (artifact.get("name"), artifact.get("version")) != (model["name"], model["version"]):
            failures.append("the hallmark names a different model version")
        key = next((k for k in evidence["public_keys"] if k["key_id"] == mark["key_id"]), None)
        if key is None:
            failures.append("the signing key is not in the package")
        else:
            try:
                from cryptography.exceptions import InvalidSignature
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            except ImportError:
                print("signature            NOT CHECKED: pip install cryptography")
                failures.append("signature not checked")
            else:
                message = mark["message_prefix"].encode("ascii") + body_text.encode("utf-8")
                public = Ed25519PublicKey.from_public_bytes(base64.b64decode(key["public_key"]))
                try:
                    public.verify(base64.b64decode(mark["signature"]), message)
                    print(f"signature            valid, key {key['key_id']}")
                except InvalidSignature:
                    failures.append("the hallmark signature is not valid")
            print(f"public key           {key['public_key'] if key else '?'}")
        print(f"hallmark             {mark['id']} ({mark['stage']})")

    if failures:
        print("\\nNOT VERIFIED: " + "; ".join(failures))
        return 1
    print(f"\\nVERIFIED: {model['name']} v{model['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''.replace("PREFIX", DIGEST_PREFIX)
