"""No executable weights, and archives cannot escape or explode (docs/hub.md, H2)."""

from __future__ import annotations

import stat
import zipfile

import pytest

from assay.hub.safety import UnsafeImportError, extract_zip, file_verdict, safe_relative_path


@pytest.mark.parametrize(
    "path",
    [
        "pytorch_model.bin",
        "model.pt",
        "weights.pth",
        "model.pkl",
        "pipeline.joblib",
        "last.ckpt",
        "tf_model.h5",
        "model.keras",
        "flax_model.msgpack",
        "modeling_custom.py",
        "arrays.npy",
        "saved_model.pb",
        "sub/dir/MODEL.PKL",
    ],
)
def test_formats_that_can_run_code_are_refused(path):
    assert file_verdict(path) == "refuse"


@pytest.mark.parametrize(
    "path",
    [
        "model.safetensors",
        "onnx/model.onnx",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "config.json",
        "tokenizer.model",
        "train.csv",
        "data/part-0.parquet",
        "README.md",
        "LICENSE",
    ],
)
def test_data_formats_are_accepted(path):
    assert file_verdict(path) == "accept"


@pytest.mark.parametrize("path", [".gitattributes", ".git/config", "weird.xyz"])
def test_metadata_and_unknown_types_are_skipped(path):
    assert file_verdict(path) == "skip"


@pytest.mark.parametrize("path", ["../evil.csv", "/etc/passwd", "a/../../b.csv", "C:/x.csv"])
def test_escaping_paths_are_refused(path):
    with pytest.raises(UnsafeImportError):
        safe_relative_path(path)


def _zip(path, members):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def test_extract_keeps_safe_members_and_reports_the_rest(tmp_path):
    archive = _zip(
        tmp_path / "d.zip",
        {"train.csv": "a,b\n1,2\n", "model.pkl": b"\x80\x04", "notes.xyz": "x"},
    )
    result = extract_zip(archive, tmp_path / "out", max_bytes=10_000, max_files=10)
    assert [f.path for f in result.accepted] == ["train.csv"]
    assert result.refused == ["model.pkl"]
    assert result.skipped == ["notes.xyz"]
    assert (tmp_path / "out" / "train.csv").read_text() == "a,b\n1,2\n"
    assert not (tmp_path / "out" / "model.pkl").exists()


def test_zip_slip_is_refused_before_anything_is_written(tmp_path):
    archive = _zip(tmp_path / "d.zip", {"ok.csv": "a\n1\n", "../../escape.csv": "a\n1\n"})
    with pytest.raises(UnsafeImportError, match="escapes"):
        extract_zip(archive, tmp_path / "out", max_bytes=10_000, max_files=10)
    assert not (tmp_path / "out" / "ok.csv").exists()
    assert not (tmp_path / "escape.csv").exists()


def test_zip_bomb_is_refused(tmp_path):
    # Ten megabytes of zeros compress to a few kilobytes: far past the ratio.
    archive = _zip(tmp_path / "bomb.zip", {"zeros.csv": b"0" * 10_000_000})
    with pytest.raises(UnsafeImportError, match="suspiciously"):
        extract_zip(archive, tmp_path / "out", max_bytes=100_000_000, max_files=10)


def test_declared_size_over_the_cap_is_refused(tmp_path):
    archive = _zip(tmp_path / "big.zip", {"a.csv": "x" * 5000})
    with pytest.raises(UnsafeImportError, match="limit"):
        extract_zip(archive, tmp_path / "out", max_bytes=1000, max_files=10)


def test_too_many_members_is_refused(tmp_path):
    archive = _zip(tmp_path / "many.zip", {f"f{i}.csv": "a" for i in range(5)})
    with pytest.raises(UnsafeImportError, match="files"):
        extract_zip(archive, tmp_path / "out", max_bytes=10_000, max_files=3)


def test_links_are_refused(tmp_path):
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo("link.csv")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(UnsafeImportError, match="link"):
        extract_zip(archive, tmp_path / "out", max_bytes=10_000, max_files=10)


def test_not_a_zip_is_refused(tmp_path):
    bogus = tmp_path / "x.zip"
    bogus.write_bytes(b"not a zip")
    with pytest.raises(UnsafeImportError, match="zip"):
        extract_zip(bogus, tmp_path / "out", max_bytes=10_000, max_files=10)
