#!/usr/bin/env python3
"""Bounded read-only collection of explicitly supplied training roots into a NEW zip."""
import argparse
import datetime
import hashlib
import json
import zipfile
from pathlib import Path

from archive_sidemove_research import GROUPS, SECRET, TEXT, TRANSPORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True, help="group01_initial=/absolute/authorized/path (repeat per run)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {}
    for item in args.root:
        tag, location = item.split("=", 1)
        if tag not in GROUPS or not Path(location).is_absolute():
            parser.error("Use a known group/run tag and an explicit absolute path")
        if tag in roots:
            parser.error("Duplicate tag")
        roots[tag] = str(Path(location).resolve())
    if any(args.output.resolve().is_relative_to(Path(root)) for root in roots.values()):
        parser.error("Write the snapshot outside ALL training roots")
    manifest = {"checked_at": datetime.datetime.now().astimezone().isoformat(), "roots": roots, "mode": "read-only, non-atomic across processes; per-file stat changes detected", "files": [], "excluded": [], "checkpoints": []}
    # x mode forbids overwriting old snapshots.
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for tag, location in roots.items():
            root = Path(location)
            files = set()
            for sub in ["outputs", "provenance", "scripts", "configs", "ar5", "Ultra/ar5", "Ultra/scripts", "Ultra/configs"]:
                folder = root / sub
                if folder.exists():
                    files.update(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
            for path in sorted(files):
                rel = path.relative_to(root)
                if any(part in {"__pycache__", ".runtime", ".sim-assets", ".git"} for part in rel.parts):
                    continue
                before = path.stat()
                if path.suffix == ".pt":
                    manifest["checkpoints"].append({"source": str(path), "bytes": before.st_size, "mtime_ns": before.st_mtime_ns, "sha256": None, "archived": False, "reason": "weights outside code/results/video snapshot"})
                    continue
                if path.suffix not in TEXT - {".log"}:
                    continue
                if path.name in TRANSPORT or any(word in path.name.lower() for word in ["connection", "credential", "secret", "token"]) or before.st_size > 100_000_000:
                    manifest["excluded"].append({"source": str(path), "reason": "transport/credential filename or file budget"})
                    continue
                data = path.read_bytes()
                text = data.decode("utf-8", errors="replace")
                if any(word in text.lower() for word in ["token", "password", "secret", "api_key", "private key"]) and SECRET.search(text):
                    manifest["excluded"].append({"source": str(path), "reason": "credential literal guard"})
                    continue
                after = path.stat()
                name = tag + "/" + str(rel)
                archive.writestr(name, data)
                manifest["files"].append({"source": str(path), "entry": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "source_mtime_ns": before.st_mtime_ns, "changed_during_read": (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size)})
        archive.writestr("snapshot_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"output": str(args.output), "files": len(manifest["files"]), "changed_during_read": sum(p["changed_during_read"] for p in manifest["files"])}))


if __name__ == "__main__":
    main()
