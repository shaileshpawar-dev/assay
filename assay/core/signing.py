"""Ed25519 signatures for hallmarks (Phase 2, docs/hallmarks.md).

A hallmark's signature covers ``assay/hallmark/v1``, a newline, and the
canonical JSON of its body. The prefix keeps a hallmark signature from meaning
anything else signed with the same key, and versions the format.

Keys:

- **The signing key** comes from ``ASSAY_RELEASE__SIGNING_KEY`` (PKCS#8 PEM,
  from a secret store), else from the file at ``release.signing_key_path``,
  generated on first use and readable by its owner only where the operating
  system supports that. It is never printed, logged or returned.
- **Trusted public keys** are the signing key's own, every ``*.pub`` file in
  the key directory's ``public/`` folder (each key that ever signed is written
  there), and ``release.trusted_public_keys``. Never the database: a forger
  who can write the database must not be able to vouch for their own key
  there.

A signature proves that a body has not changed since a holder of the key
issued it. It is no defence against someone who holds the key, and it says
nothing about whether a hallmark is still current.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from assay.core.config import Settings, get_settings
from assay.core.digest import canonical_json
from assay.core.exceptions import SigningError
from assay.core.logging import get_logger

logger = get_logger(__name__)

ALGORITHM = "ed25519"
MESSAGE_PREFIX = b"assay/hallmark/v1\n"


def signing_message(body: Mapping[str, Any] | str) -> bytes:
    """The bytes a hallmark signature covers.

    ``body`` is the body itself, or the canonical JSON text already stored for
    it -- verification signs nothing new, so it uses the stored text as is.
    """
    payload = body.encode("utf-8") if isinstance(body, str) else canonical_json(body)
    return MESSAGE_PREFIX + payload


def key_id_of(public_raw: bytes) -> str:
    """``ed25519:`` and the first 16 hex characters of SHA-256(raw public key)."""
    return f"{ALGORITHM}:{hashlib.sha256(public_raw).hexdigest()[:16]}"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.strip(), validate=True)


def verify_signature(public_raw: bytes, message: bytes, signature: str) -> bool:
    """Whether ``signature`` (base64) is a valid signature of ``message``."""
    try:
        Ed25519PublicKey.from_public_bytes(public_raw).verify(_unb64(signature), message)
    except (InvalidSignature, ValueError, binascii.Error, TypeError):
        return False
    return True


@dataclass(frozen=True)
class SigningKey:
    """The private key and what identifies it. Its repr never shows the key."""

    private: Ed25519PrivateKey = field(repr=False)
    public_raw: bytes
    key_id: str
    source: str  # "environment" or "file"

    @classmethod
    def of(cls, private: Ed25519PrivateKey, source: str) -> SigningKey:
        public_raw = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        return cls(private, public_raw, key_id_of(public_raw), source)

    def sign(self, message: bytes) -> str:
        return _b64(self.private.sign(message))


def _load_pem(data: bytes, source: str) -> SigningKey:
    try:
        private = serialization.load_pem_private_key(data, password=None)
    except (ValueError, TypeError) as exc:
        raise SigningError(
            f"the hallmark signing key from the {source} is not a readable, unencrypted "
            "PKCS#8 PEM private key",
            source=source,
        ) from exc
    if not isinstance(private, Ed25519PrivateKey):
        raise SigningError(
            f"the hallmark signing key from the {source} is not an Ed25519 key",
            source=source,
        )
    return SigningKey.of(private, source)


def _pem(private: Ed25519PrivateKey) -> bytes:
    return private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _stamp(path: Path) -> tuple[int, int, int] | None:
    """What tells one key file from the next: its file id, mtime and size.

    The mtime alone is not enough. Windows advances file times in clock ticks
    of about 15 ms, and some filesystems in whole seconds, so a rotation soon
    after the key was written can leave the mtime and size unchanged. A
    rotation replaces the file, though, and that gives the path a new file id.
    """
    try:
        found = path.stat()
    except FileNotFoundError:
        return None
    return found.st_ino, found.st_mtime_ns, found.st_size


def _write_owner_only(path: Path, data: bytes, exclusive: bool) -> None:
    """Write ``data`` to a file only its owner can read (where the OS allows)."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


class Keyring:
    """The signing key, and the public keys a hallmark may be verified with."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._key: SigningKey | None = None
        self._key_stamp: tuple[int, int, int] | None = None
        self._trusted: dict[str, bytes] | None = None

    # -- locations ---------------------------------------------------------- #
    @property
    def key_path(self) -> Path:
        return self.settings.release.key_path(self.settings.paths.state_dir)

    @property
    def public_dir(self) -> Path:
        return self.key_path.parent / "public"

    # -- the signing key ---------------------------------------------------- #
    def signing_key(self) -> SigningKey:
        """The key new hallmarks are signed with; generated on first use.

        A key file is re-read when it changes, so a rotation by another
        process is picked up at the next signature.
        """
        with self._lock:
            secret = self.settings.release.signing_key
            if secret is not None:
                if self._key is None or self._key.source != "environment":
                    self._key = _load_pem(secret.get_secret_value().encode(), "environment")
                    self._publish(self._key)
                return self._key
            path = self.key_path
            stamp = _stamp(path)
            if self._key is None or stamp != self._key_stamp:
                key = self._generate(path) if stamp is None else self._read(path)
                self._publish(key)
                self._key, self._key_stamp = key, _stamp(path)
            return self._key

    def _read(self, path: Path) -> SigningKey:
        # A key another process is writing at this instant may be incomplete.
        for attempt in range(20):
            try:
                return _load_pem(path.read_bytes(), "file")
            except SigningError:
                if attempt == 19:
                    raise
                time.sleep(0.05)
        raise AssertionError("unreachable")  # pragma: no cover

    def _generate(self, path: Path) -> SigningKey:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        private = Ed25519PrivateKey.generate()
        try:
            _write_owner_only(path, _pem(private), exclusive=True)
        except FileExistsError:
            return self._read(path)  # another process generated it first
        key = SigningKey.of(private, "file")
        logger.warning(
            "signing.key_generated",
            extra={
                "key_id": key.key_id,
                "path": str(path),
                "note": "a new hallmark signing key; in production, supply one from a "
                "secret store via ASSAY_RELEASE__SIGNING_KEY",
            },
        )
        return key

    def _publish(self, key: SigningKey) -> None:
        """Keep the key's public half where verification looks for trusted keys."""
        self.public_dir.mkdir(parents=True, exist_ok=True)
        target = self.public_dir / f"{key.key_id.split(':', 1)[1]}.pub"
        if not target.exists():
            target.write_text(_b64(key.public_raw) + "\n", encoding="ascii")
        self._trusted = None

    def sign(self, body: Mapping[str, Any]) -> tuple[str, str]:
        """Sign a hallmark body: returns (key id, base64 signature)."""
        key = self.signing_key()
        return key.key_id, key.sign(signing_message(body))

    def rotate(self) -> SigningKey:
        """Start signing with a new key; the old public key stays trusted.

        The old private key is overwritten: nothing needs it any more, and a
        retired private key left on disk is a liability.
        """
        with self._lock:
            if self.settings.release.signing_key is not None:
                raise SigningError(
                    "the signing key comes from ASSAY_RELEASE__SIGNING_KEY; rotate it in "
                    "the secret store and list the old public key in "
                    "release.trusted_public_keys"
                )
            old = self.signing_key()
            private = Ed25519PrivateKey.generate()
            temporary = self.key_path.with_suffix(".pem.new")
            _write_owner_only(temporary, _pem(private), exclusive=False)
            os.replace(temporary, self.key_path)
            key = SigningKey.of(private, "file")
            self._publish(key)
            self._key, self._key_stamp = key, _stamp(self.key_path)
            logger.warning(
                "signing.key_rotated", extra={"from_key_id": old.key_id, "key_id": key.key_id}
            )
            return key

    # -- verification ------------------------------------------------------- #
    def trusted_keys(self) -> dict[str, bytes]:
        """Key id to raw public key, for every key a hallmark may be verified with."""
        with self._lock:
            if self._trusted is not None:
                return dict(self._trusted)
            trusted: dict[str, bytes] = {}
            if self.public_dir.is_dir():
                for path in sorted(self.public_dir.glob("*.pub")):
                    raw = self._decode_public(path.read_text(encoding="ascii"), str(path))
                    if raw is not None:
                        trusted[key_id_of(raw)] = (
                            raw  # the id comes from the key, not the name
                        )
            for index, text in enumerate(self.settings.release.trusted_public_keys):
                raw = self._decode_public(text, f"release.trusted_public_keys[{index}]")
                if raw is not None:
                    trusted[key_id_of(raw)] = raw
            if self._key is not None:
                trusted[self._key.key_id] = self._key.public_raw
            self._trusted = trusted
            return dict(trusted)

    @staticmethod
    def _decode_public(text: str, where: str) -> bytes | None:
        try:
            raw = _unb64(text)
            Ed25519PublicKey.from_public_bytes(raw)
        except (ValueError, binascii.Error):
            logger.warning("signing.public_key_unreadable", extra={"where": where})
            return None
        return raw

    def public_key(self, key_id: str) -> bytes | None:
        key = self.trusted_keys().get(key_id)
        if key is None:
            with self._lock:
                self._trusted = None  # a key published since the last look
            key = self.trusted_keys().get(key_id)
        return key

    def verify(self, key_id: str, message: bytes, signature: str) -> bool:
        public = self.public_key(key_id)
        return public is not None and verify_signature(public, message, signature)

    def current_key_id(self) -> str | None:
        """The signing key's id, or None while no key exists yet (never generates one)."""
        if self.settings.release.signing_key is not None or self.key_path.exists():
            return self.signing_key().key_id
        return None

    def public_keys(self) -> list[dict[str, Any]]:
        """The trusted public keys, for verifying hallmarks outside Assay."""
        current = self.current_key_id()
        return [
            {
                "key_id": key_id,
                "algorithm": ALGORITHM,
                "public_key": _b64(raw),
                "signing": key_id == current,
            }
            for key_id, raw in sorted(self.trusted_keys().items())
        ]


_KEYRING: Keyring | None = None
_KEYRING_LOCK = threading.Lock()


def get_keyring() -> Keyring:
    global _KEYRING
    if _KEYRING is None:
        with _KEYRING_LOCK:
            if _KEYRING is None:
                _KEYRING = Keyring()
    return _KEYRING


def set_keyring(keyring: Keyring | None) -> None:
    global _KEYRING
    _KEYRING = keyring
