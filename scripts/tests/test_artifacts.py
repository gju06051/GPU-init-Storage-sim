"""The downloader must preserve provenance and existing files."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile

import pytest

spec = importlib.util.spec_from_file_location("fetch_artifacts", Path(__file__).parents[1] / "fetch_artifacts.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def record(name, data):
    return {"path": "gpu_emulator/docs/data/test/" + name, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def archive(path, rows):
    with tarfile.open(path, "w:gz") as tar:
        for r, data in rows:
            info = tarfile.TarInfo("source/" + r["path"])
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_restore_and_refuse_overwrite(tmp_path):
    r = record("sample.json", b"original")
    source = tmp_path / "data.tar.gz"
    archive(source, [(r, b"original")])
    root = tmp_path / "checkout"
    assert fetch.restore(source, [r], root) == 1
    assert fetch.restore(source, [r], root) == 0
    (root / r["path"]).write_bytes(b"local edit")
    with pytest.raises(ValueError, match="refusing overwrite"):
        fetch.restore(source, [r], root)


def test_bad_or_missing_data_is_not_published(tmp_path):
    good, bad = record("good", b"abc"), record("bad", b"xyz")
    source = tmp_path / "data.tar.gz"
    archive(source, [(good, b"abc"), (bad, b"bad")])
    root = tmp_path / "checkout"
    with pytest.raises(ValueError, match="checksum"):
        fetch.restore(source, [good, bad], root)
    assert not root.exists()
    archive(source, [(good, b"abc")])
    with pytest.raises(ValueError, match="missing"):
        fetch.restore(source, [good, bad], root)
    assert not root.exists()


def test_reject_escape_and_symlink(tmp_path):
    with pytest.raises(ValueError, match="invalid artifact path"):
        fetch.destination(tmp_path, "gpu_emulator/docs/data/../../../../outside")
    root = tmp_path / "checkout"
    (root / "gpu_emulator/docs").mkdir(parents=True)
    (root / "gpu_emulator/docs/data").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        fetch.destination(root, "gpu_emulator/docs/data/outside")


def test_packaged_archive_restores_optional_evidence(tmp_path):
    import json
    manifest = json.loads(fetch.MANIFEST.read_text())
    source = fetch.ROOT / "artifacts" / manifest["archive"]["name"]
    assert fetch.matches(source, manifest["archive"])
    selections = {}
    for row in manifest["files"]:
        if not row["bundled"]:
            selections.setdefault(row["path"].split("/")[3], row)
    records = list(selections.values())
    assert len(records) == 3
    assert fetch.restore(source, records, tmp_path) == len(records)
    for row in records:
        assert fetch.matches(tmp_path / row["path"], row)
