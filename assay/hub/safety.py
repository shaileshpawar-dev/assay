"""What an import may bring onto disk, and how archives are unpacked.

Model weights in pickle-based formats (``.bin``, ``.pt``, ``.pkl``, ``.joblib``,
``.ckpt``) can run arbitrary code the moment they are loaded, and Keras files
(``.h5``, ``.keras``) can carry Lambda layers that do the same. The hub accepts
none of them: only formats that are data and nothing else. A repository that
offers the same weights as ``.safetensors`` and ``.bin`` imports the first and
skips the second; a repository that offers only pickles imports nothing.

Archives (Kaggle datasets arrive as zip files) are unpacked member by member,
refusing any path that would land outside the target directory, any link, and
any archive whose expansion passes the byte cap or a suspicious ratio.
"""

from __future__ import annotations

import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from assay.core.exceptions import AssayError

FileVerdict = Literal["accept", "refuse", "skip"]

# Data, configuration and documentation: safe to store and to read.
SAFE_SUFFIXES = frozenset(
    {
        # weights and graphs that hold no code
        ".safetensors",
        ".onnx",
        ".gguf",
        # tokenizers and configuration
        ".json",
        ".txt",
        ".model",  # sentencepiece: a protobuf
        ".tiktoken",
        ".yaml",
        ".yml",
        ".md",
        ".jinja",
        # tabular and text data
        ".csv",
        ".tsv",
        ".parquet",
        ".jsonl",
        ".arff",
        ".xml",
        # images and audio inside datasets
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".wav",
        ".mp3",
        ".flac",
    }
)

# Formats that can execute code when loaded. Refused, never skipped silently.
EXECUTABLE_SUFFIXES = frozenset(
    {
        ".bin",
        ".pt",
        ".pth",
        ".pkl",
        ".pickle",
        ".joblib",
        ".ckpt",
        ".h5",
        ".hdf5",
        ".keras",
        ".npy",
        ".npz",
        ".msgpack",
        ".py",
        ".pyc",
        ".so",
        ".dll",
        ".exe",
        ".sh",
        ".bat",
        ".ps1",
        ".ipynb",
        ".mar",
        ".pb",  # TensorFlow SavedModel graphs can call arbitrary ops
    }
)

# A zip that expands more than this many times its own size is treated as a
# bomb. Real CSVs compress well, so the bar is high.
MAX_EXPANSION_RATIO = 200


class UnsafeImportError(AssayError):
    """An import would bring something unsafe onto disk."""

    code = "unsafe_import"
    http_status = 422


def suffix_of(path: str) -> str:
    name = PurePosixPath(path.replace("\\", "/")).name.lower()
    return "." + name.rsplit(".", 1)[-1] if "." in name else ""


def file_verdict(path: str) -> FileVerdict:
    """Whether one file may be imported.

    ``refuse``: a format that can run code. ``skip``: harmless but not useful
    (git metadata, files without a known type). ``accept``: everything else.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if any(part.startswith(".") for part in posix.parts):  # .gitattributes, .git/
        return "skip"
    suffix = suffix_of(path)
    if suffix in EXECUTABLE_SUFFIXES:
        return "refuse"
    if suffix in SAFE_SUFFIXES:
        return "accept"
    if posix.name.lower() in {"license", "licence", "readme", "notice", "copying"}:
        return "accept"
    return "skip"


def safe_relative_path(path: str) -> PurePosixPath:
    """A member path that cannot leave its directory, or an error."""
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or not posix.parts or ".." in posix.parts or ":" in posix.parts[0]:
        raise UnsafeImportError(f"path escapes the import directory: {path!r}", path=path)
    return posix


@dataclass
class ExtractedFile:
    path: str
    size: int


@dataclass
class Extraction:
    accepted: list[ExtractedFile]
    refused: list[str]
    skipped: list[str]


def extract_zip(
    archive: Path,
    dest: Path,
    *,
    max_bytes: int,
    max_files: int,
    max_ratio: int = MAX_EXPANSION_RATIO,
) -> Extraction:
    """Unpack the safe members of a zip into ``dest``.

    Every check happens on the archive's directory before a byte is written:
    member count, declared sizes, the expansion ratio, links and paths. Writing
    then counts real bytes too, since a member's declared size can lie.
    """
    dest = dest.resolve()
    accepted: list[ExtractedFile] = []
    refused: list[str] = []
    skipped: list[str] = []
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise UnsafeImportError("the download is not a valid zip archive") from exc
    with zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if len(members) > max_files:
            raise UnsafeImportError(
                f"archive holds {len(members)} files; the limit is {max_files}",
                files=len(members),
                limit=max_files,
            )
        declared = sum(m.file_size for m in members)
        if declared > max_bytes:
            raise UnsafeImportError(
                f"archive expands to {declared} bytes; the limit is {max_bytes}",
                bytes=declared,
                limit=max_bytes,
            )
        compressed = max(1, archive.stat().st_size)
        if declared / compressed > max_ratio:
            raise UnsafeImportError(
                "archive expands suspiciously far for its size",
                ratio=round(declared / compressed),
                limit=max_ratio,
            )
        plan: list[tuple[zipfile.ZipInfo, Path]] = []
        for member in members:
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise UnsafeImportError(
                    f"archive contains a link: {member.filename!r}", path=member.filename
                )
            relative = safe_relative_path(member.filename)
            target = (dest / Path(*relative.parts)).resolve()
            if not target.is_relative_to(dest):
                raise UnsafeImportError(
                    f"path escapes the import directory: {member.filename!r}",
                    path=member.filename,
                )
            verdict = file_verdict(member.filename)
            if verdict == "refuse":
                refused.append(member.filename)
            elif verdict == "skip":
                skipped.append(member.filename)
            else:
                plan.append((member, target))

        written = 0
        for member, target in plan:
            target.parent.mkdir(parents=True, exist_ok=True)
            size = 0
            with zf.open(member) as source, target.open("wb") as sink:
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    written += len(chunk)
                    if written > max_bytes:
                        sink.close()
                        target.unlink(missing_ok=True)
                        raise UnsafeImportError(
                            "archive expanded past the byte limit while unpacking",
                            limit=max_bytes,
                        )
                    sink.write(chunk)
            accepted.append(ExtractedFile(path=member.filename, size=size))
    return Extraction(accepted=accepted, refused=refused, skipped=skipped)
