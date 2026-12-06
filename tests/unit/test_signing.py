"""Hallmark signatures (docs/hallmarks.md).

Ed25519 over ``assay/hallmark/v1`` + newline + canonical JSON. Keys are
trusted from the key directory and configuration, never from the database.
"""

from __future__ import annotations

import base64
import os
import stat

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import SecretStr

from assay.core.digest import canonical_json
from assay.core.exceptions import SigningError
from assay.core.signing import (
    MESSAGE_PREFIX,
    Keyring,
    key_id_of,
    signing_message,
    verify_signature,
)

BODY = {"id": "hm_1", "artifact": {"digest": "sha256:" + "a" * 64}, "n": 1}


def _settings(settings, tmp_path, **release):
    values = {"signing_key_path": tmp_path / "keys" / "hallmark.pem", **release}
    return settings.model_copy(update={"release": settings.release.model_copy(update=values)})


@pytest.fixture
def keyring(settings, tmp_path) -> Keyring:
    return Keyring(_settings(settings, tmp_path))


def _pem(private: Ed25519PrivateKey) -> str:
    return private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def test_the_message_is_the_prefix_and_the_canonical_body():
    assert signing_message(BODY) == MESSAGE_PREFIX + canonical_json(BODY)
    assert signing_message(canonical_json(BODY).decode()) == signing_message(BODY)
    assert MESSAGE_PREFIX == b"assay/hallmark/v1\n"


def test_a_key_is_generated_on_first_use_and_then_reused(keyring):
    assert not keyring.key_path.exists()
    first = keyring.signing_key()
    assert keyring.key_path.is_file()
    assert first.key_id.startswith("ed25519:") and len(first.key_id) == 8 + 16
    assert first.key_id == key_id_of(first.public_raw)
    assert Keyring(keyring.settings).signing_key().key_id == first.key_id


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_the_key_file_is_readable_by_its_owner_only(keyring):
    keyring.signing_key()
    assert stat.S_IMODE(keyring.key_path.stat().st_mode) == 0o600


def test_a_signature_verifies_and_any_change_does_not(keyring):
    key_id, signature = keyring.sign(BODY)
    assert keyring.verify(key_id, signing_message(BODY), signature)
    assert not keyring.verify(key_id, signing_message({**BODY, "n": 2}), signature)
    # The same body under another prefix is another message.
    assert not keyring.verify(key_id, b"assay/other/v1\n" + canonical_json(BODY), signature)
    assert not keyring.verify(key_id, signing_message(BODY), "not base64!")


def test_another_key_does_not_verify(keyring, settings, tmp_path):
    other = Keyring(_settings(settings, tmp_path / "other"))
    key_id, signature = other.sign(BODY)
    # Not in this keyring's trusted keys at all...
    assert keyring.public_key(key_id) is None
    assert not keyring.verify(key_id, signing_message(BODY), signature)
    # ...and no other key's public half verifies it either.
    mine = keyring.signing_key()
    assert not verify_signature(mine.public_raw, signing_message(BODY), signature)


def test_rotation_keeps_earlier_signatures_verifiable(keyring):
    old = keyring.signing_key()
    old_id, old_signature = keyring.sign(BODY)
    new = keyring.rotate()

    assert new.key_id != old.key_id
    assert keyring.sign(BODY)[0] == new.key_id
    assert keyring.verify(old_id, signing_message(BODY), old_signature)

    fresh = Keyring(keyring.settings)
    assert fresh.signing_key().key_id == new.key_id
    assert fresh.verify(old_id, signing_message(BODY), old_signature)
    # The old private key is gone: the key file holds only the new one.
    assert keyring.key_path.read_text() == _pem(new.private)


def test_another_process_signs_with_the_rotated_key(keyring):
    other = Keyring(keyring.settings)
    other.signing_key()
    new = keyring.rotate()
    assert other.sign(BODY)[0] == new.key_id


def test_a_rotation_within_one_clock_tick_is_still_seen(keyring):
    """Windows file times move in ~15 ms ticks: a rotation that soon after the
    key was written leaves the same mtime and size. The new file id shows it."""
    other = Keyring(keyring.settings)
    other.signing_key()
    before = keyring.key_path.stat()
    new = keyring.rotate()
    os.utime(keyring.key_path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert keyring.key_path.stat().st_size == before.st_size

    assert other.sign(BODY)[0] == new.key_id


def test_a_key_from_a_secret_store_is_used_and_cannot_be_rotated_here(settings, tmp_path):
    private = Ed25519PrivateKey.generate()
    keyring = Keyring(_settings(settings, tmp_path, signing_key=SecretStr(_pem(private))))
    key = keyring.signing_key()

    assert key.source == "environment"
    assert not keyring.key_path.exists()
    assert key.key_id == key_id_of(
        private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    )
    with pytest.raises(SigningError, match="secret store"):
        keyring.rotate()


def test_an_unreadable_or_foreign_key_is_refused(settings, tmp_path):
    keyring = Keyring(_settings(settings, tmp_path, signing_key=SecretStr("not a key")))
    with pytest.raises(SigningError, match="PKCS#8"):
        keyring.signing_key()

    from cryptography.hazmat.primitives.asymmetric import ec

    foreign = ec.generate_private_key(ec.SECP256R1()).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    keyring = Keyring(_settings(settings, tmp_path, signing_key=SecretStr(foreign.decode())))
    with pytest.raises(SigningError, match="not an Ed25519 key"):
        keyring.signing_key()


def test_trust_comes_from_the_key_directory_and_configuration_only(
    keyring, settings, tmp_path
):
    old_id, signature = keyring.sign(BODY)
    keyring.rotate()
    # Delete the retired key's public half: nothing vouches for it any more.
    (keyring.public_dir / f"{old_id.split(':')[1]}.pub").unlink()
    fresh = Keyring(keyring.settings)
    assert not fresh.verify(old_id, signing_message(BODY), signature)

    # Listing its public key in configuration trusts it again.
    raw = [k for k in keyring.public_keys() if k["key_id"] == old_id]
    assert raw == []  # gone from the listing too
    other = Ed25519PrivateKey.generate()
    public = other.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    configured = Keyring(
        _settings(settings, tmp_path, trusted_public_keys=[base64.b64encode(public).decode()])
    )
    assert configured.public_key(key_id_of(public)) == public


def test_a_public_key_file_cannot_claim_another_id(keyring):
    """The id comes from the key's bytes, never from the file's name."""
    keyring.signing_key()
    impostor = (
        Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )
    current = keyring.signing_key().key_id
    (keyring.public_dir / "renamed.pub").write_text(base64.b64encode(impostor).decode())
    trusted = Keyring(keyring.settings).trusted_keys()
    assert trusted[current] == keyring.signing_key().public_raw
    assert trusted[key_id_of(impostor)] == impostor


def test_listing_keys_shows_public_halves_only_and_generates_nothing(keyring):
    assert keyring.public_keys() == []
    assert not keyring.key_path.exists()

    key = keyring.signing_key()
    [listed] = keyring.public_keys()
    assert set(listed) == {"key_id", "algorithm", "public_key", "signing"}
    assert listed["signing"] is True and listed["key_id"] == key.key_id
    assert "PRIVATE" not in str(keyring.public_keys())
    assert "private" not in repr(key).lower().replace("signingkey", "")
