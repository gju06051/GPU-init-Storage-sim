#!/usr/bin/env python3
"""Restore the selected A100 measurements from the packaged evidence archive."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/data_manifest.json"


def destination(root, name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not name.startswith("gpu_emulator/docs/data/"):
        raise ValueError("invalid artifact path: " + name)
    target = root / name
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("artifact destination escapes checkout: " + name)
    return target


def matches(path, record):
    return path.is_file() and path.stat().st_size == record["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]


def restore(archive, records, root=ROOT):
    """Validate the complete requested set before publishing any new files."""
    pending = {}
    for record in records:
        target = destination(root, record["path"])
        if target.exists():
            if not matches(target, record):
                raise ValueError("existing artifact differs; refusing overwrite: " + record["path"])
        else:
            pending[record["path"]] = record
    if not pending:
        return 0
    with tempfile.TemporaryDirectory(prefix="gids-evidence-") as temp:
        staged = {}
        with tarfile.open(archive, "r|*") as tar:
            for member in tar:
                name = member.name.partition("/")[2]
                if name not in pending:
                    continue
                record = pending[name]
                if name in staged or not member.isfile() or member.size != record["bytes"]:
                    raise ValueError("invalid archive member: " + name)
                with tar.extractfile(member) as source:
                    data = source.read(record["bytes"] + 1)
                if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise ValueError("artifact checksum mismatch: " + name)
                path = Path(temp) / str(len(staged))
                path.write_bytes(data)
                staged[name] = path
        missing = pending.keys() - staged.keys()
        if missing:
            raise ValueError("archive is missing requested artifacts: " + ", ".join(sorted(missing)[:5]))
        for name, source in staged.items():
            target = destination(root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Create exclusively; a concurrent writer must not be overwritten.
            with target.open("xb") as stream:
                stream.write(source.read_bytes())
    return len(pending)


def main():
    manifest = json.loads(MANIFEST.read_text())
    groups = sorted({r["path"].split("/")[3] for r in manifest["files"]})
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", action="append", choices=groups, help="campaign; repeat to select several (default: all)")
    p.add_argument("--archive", type=Path, help="use a different evidence archive with the same file hashes")
    p.add_argument("--check", action="store_true", help="verify selected evidence already on disk")
    p.add_argument("--bundled", action="store_true", help="select only evidence shipped with the source")
    a = p.parse_args()
    records = [r for r in manifest["files"] if (not a.group or r["path"].split("/")[3] in a.group)
               and (not a.bundled or r["bundled"])]
    bad = [r for r in records if not matches(destination(ROOT, r["path"]), r)]
    if a.check:
        if bad:
            p.exit(1, f"{len(bad)} missing or changed artifacts; first: {bad[0]['path']}\n")
        print(f"PASS: {len(records)} artifact hashes")
        return
    if not bad:
        print(f"All {len(records)} selected artifacts already verified.")
        return
    try:
        if a.archive:
            archive = a.archive
        else:
            for record in bad:
                if record["bundled"]:
                    raise ValueError("restore the bundled file from the release checkout: " + record["path"])
            archive = ROOT / "artifacts" / manifest["archive"]["name"]
            if not matches(archive, manifest["archive"]):
                raise ValueError("missing or changed packaged A100 evidence archive: " + str(archive))
        count = restore(archive, records)
    except (OSError, ValueError, tarfile.TarError) as error:
        p.exit(1, str(error) + "\n")
    print(f"Restored {count} files; selected evidence matches the release manifest.")


if __name__ == "__main__":
    main()
