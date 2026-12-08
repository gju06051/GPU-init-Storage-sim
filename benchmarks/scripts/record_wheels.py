"""Record downloaded package hashes; does not execute GPU work."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = []
for path in sorted((root / "wheelhouse").glob("*.whl")):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    rows.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
(root / "env/wheels.lock.json").write_text(json.dumps(rows, indent=2) + "\n")
print(f"Recorded {len(rows)} wheel checksums")
