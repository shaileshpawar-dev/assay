"""A hallmark's signature covers every character of its body (Hypothesis).

The Phase 2 gate: a hallmark whose stored body differs from the signed one
by a single character does not verify -- whichever character, and whatever
it was changed to.
"""

from __future__ import annotations

import base64

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from assay.core.signing import SigningKey, signing_message, verify_signature
from assay.release.hallmarks import (
    ArtifactRef,
    Check,
    HallmarkBody,
    Scope,
)
from assay.schemas.evaluation import PolicyReference

EXACT = settings(max_examples=200, deadline=None, database=None)

KEY = SigningKey.of(Ed25519PrivateKey.generate(), "test")

names = st.from_regex(r"[a-z][a-z0-9_-]{2,20}", fullmatch=True)
digests = st.text("0123456789abcdef", min_size=64, max_size=64).map(lambda h: "sha256:" + h)


@st.composite
def bodies(draw) -> str:
    body = HallmarkBody(
        id="hm_" + draw(st.text("0123456789abcdef", min_size=32, max_size=32)),
        artifact=ArtifactRef(
            kind=draw(st.sampled_from(["model", "prompt"])),
            name=draw(names),
            version=draw(st.integers(1, 10_000)),
            digest=draw(digests),
        ),
        scope=Scope(route=draw(names), stage=draw(st.sampled_from(["staging", "production"]))),
        policy=PolicyReference(
            name="default",
            version=draw(st.none() | st.integers(1, 99)),
            digest=draw(digests),
            source="registered",
        ),
        checks=tuple(
            Check(name=n, passed=p, observed=o)
            for n, p, o in draw(
                st.lists(
                    st.tuples(names, st.booleans(), st.floats(0, 1) | st.none()), max_size=4
                )
            )
        ),
        requested_by=draw(st.text(min_size=1, max_size=12)),
        decision=draw(st.sampled_from(["granted", "forced"])),
        issued_at="2026-12-06T00:00:00.000Z",
        key_id=KEY.key_id,
    )
    return body.canonical_text()


@EXACT
@given(text=bodies(), data=st.data())
def test_any_one_changed_character_fails_the_signature(text, data):
    signature = KEY.sign(signing_message(text))
    assert verify_signature(KEY.public_raw, signing_message(text), signature)

    at = data.draw(st.integers(0, len(text) - 1), label="position")
    replacement = data.draw(st.characters(codec="utf-8"), label="replacement")
    assume(replacement != text[at])
    edited = text[:at] + replacement + text[at + 1 :]
    assert not verify_signature(KEY.public_raw, signing_message(edited), signature)


@EXACT
@given(text=bodies(), data=st.data())
def test_any_one_changed_signature_byte_fails(text, data):
    raw = bytearray(base64.b64decode(KEY.sign(signing_message(text))))
    at = data.draw(st.integers(0, len(raw) - 1), label="position")
    raw[at] ^= data.draw(st.integers(1, 255), label="xor")
    forged = base64.b64encode(bytes(raw)).decode()
    assert not verify_signature(KEY.public_raw, signing_message(text), forged)
