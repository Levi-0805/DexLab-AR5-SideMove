#!/usr/bin/env python3
"""Create or verify an append-only SideMove research snapshot. No training imports."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

GROUPS = {
    "group01_initial": "group01-GPU5-initial",
    "group02_torque": "group02-GPU6-first-round",
    "group03_original": "group03-GPU6-Ultra",
    "group03_recovery": "group03-GPU6-Ultra",
    "group04_robust": "group04-expanded-workspace",
}
SECRET = re.compile(r'''(?i)(?:["']?(?:password|token|api_key|secret)["']?\s*[:=]\s*["'][^"'\n]{8,}["']|BEGIN (?:RSA )?PRIVATE KEY)''')
TEXT = {".json", ".jsonl", ".py", ".md", ".txt", ".csv", ".log", ".toml", ".yaml", ".yml"}
TRANSPORT = {"WORK_STATE.json", "prepare_native_remote_bootstrap.py", "serve_recovery_bundle.py", "receive_native_video_model.py", "native_handover_controller.py", "eval_native_checkpoint_server.py", "receive_snapshots.py"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_records(path: Path):
    """A live writer may leave a final incomplete line; never silently drop a full line."""
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            yield n, json.loads(line)
        except json.JSONDecodeError:
            if n == len(lines) and not line.endswith(b"\n"):
                return
            raise


class Archive:
    def __init__(self, root: Path):
        if root.exists():
            raise ValueError("Snapshot exists; choose a NEW directory, do not replace historical data")
        self.root = root
        root.mkdir(parents=True)
        self.origins = []
        self.excluded = []
        self.rounds = []
        self.evaluations = []
        self.metrics_files = []

    def copy(self, source: Path, relative: Path | str) -> str | None:
        data = source.read_bytes()
        if source.name in TRANSPORT:
            self.excluded.append({"source": str(source), "reason": "transport/private operational state"})
            return None
        if source.suffix in TEXT:
            text = data.decode("utf-8", errors="replace")
            if any(w in text.lower() for w in ["token", "password", "api_key", "secret", "private key"]) and SECRET.search(text):
                self.excluded.append({"source": str(source), "reason": "credential literal guard; not copied"})
                return None
        relative = Path(relative)
        if source.suffix in {".jsonl", ".log"}:
            relative = Path(str(relative) + ".gz")
            stored = gzip.compress(data, mtime=0)
        else:
            stored = data
        dest = self.root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(stored)
        self.origins.append({"source": str(source), "archive_path": str(relative), "source_sha256": sha(data), "source_bytes": len(data), "stored_sha256": sha(stored)})
        return str(relative)

    def updates(self, source: Path, tag: str, run_id: str, raw: str, scope: str):
        group = GROUPS[tag]
        context = Path(group) / "runs" / run_id / "context.json"
        dump(self.root / context, {
            "run_id": run_id, "group": group, "raw_metrics": raw,
            "source_snapshot": "evidence/server/" + tag if scope == "server" else "evidence/local_recovery",
            "scope": scope,
            "update_definition": "One PPO update, not one complete independent trajectory",
            "historical_source_limit": "Collection-time source is archived; exact update-time source is certified only where original launch/protocol/provenance binds it. Do not infer it for every update.",
            "video_policy": "Use group videos/index.json. Missing historical per-update videos are not manufactured.",
        })
        seen = {}
        for line, record in read_records(source):
            update = record.get("iteration", record.get("update"))
            if update is None:
                self.excluded.append({"source": str(source), "line": line, "reason": "not an update record"})
                continue
            update = int(update)
            occurrence = seen.get(update, 0) + 1
            seen[update] = occurrence
            suffix = "" if occurrence == 1 else f"-occurrence-{occurrence}"
            folder = context.parent / "updates" / f"update-{update:06}{suffix}"
            global_iteration = record.get("global_iteration")
            if tag == "group03_original":
                global_iteration = update
            payload = {"run_context": str(context), "source_line": line, "update": update, "global_iteration": global_iteration, "record": record}
            dump(self.root / folder / "record.json", payload)
            self.rounds.append({"group": group, "run_id": run_id, "update": update, "global_iteration": global_iteration, "record_path": str(folder / "record.json"), "raw_metrics": raw, "source_line": line})
        self.metrics_files.append({"source": str(source), "run_context": str(context), "records": sum(seen.values()), "duplicate_update_numbers": {str(k): v for k, v in seen.items() if v > 1}})

    def server(self, base: Path):
        manifest = json.loads((base / "snapshot_manifest.json").read_text())
        for entry in manifest["files"]:
            source = base / entry["entry"]
            if sha(source.read_bytes()) != entry["sha256"]:
                raise ValueError(f"Transfer hash mismatch: {entry['entry']}")
            raw = self.copy(source, Path("evidence/server") / entry["entry"])
            if not raw:
                continue
            tag = entry["entry"].split("/")[0]
            rel = Path(entry["entry"])
            if source.suffix == ".jsonl":
                run_id = "server-" + "--".join(rel.parts[2:-1])
                self.updates(source, tag, run_id, raw, "server")
            match = re.fullmatch(r"(chain|eval|eval-noisy)-(\d+)\.json", source.name)
            if match and "briefs" not in rel.parts and "resume_history" not in rel.parts:
                kind, number = match.group(1), int(match.group(2))
                global_round = number + 3323 if tag == "group03_recovery" else number
                result = json.loads(source.read_text())
                folder = Path(GROUPS[tag]) / "evaluations" / tag / f"update-{number:06}" / kind
                dump(self.root / folder / "result.json", {"source": raw, "update": number, "global_iteration": global_round, "evaluation": result})
                self.evaluations.append({"group": GROUPS[tag], "run_id": tag, "kind": kind, "update": number, "global_iteration": global_round, "n": result.get("candidates"), "wins": result.get("successes"), "success_rate": result.get("success_rate"), "stage_completions": json.dumps(result.get("stage_completions")), "record_path": str(folder / "result.json")})
        self.copy(base / "snapshot_manifest.json", "provenance/server_readonly_snapshot.json")

    def local(self, base: Path):
        for directory in ["scripts", "reports", "artifacts", "robust-v1", "Ultra/ar5", "Ultra/configs", "Ultra/scripts", "torque/ar5", "torque/configs", "torque/scripts"]:
            root = base / directory
            if not root.exists():
                continue
            for source in sorted(root.rglob("*")):
                if not source.is_file() or source.is_symlink() or "__pycache__" in source.parts:
                    continue
                if source.suffix not in TEXT | {".png", ".pdf"}:
                    self.excluded.append({"source": str(source), "bytes": source.stat().st_size, "reason": "large weights/physics tensors not copied; metadata only"})
                    continue
                raw = self.copy(source, Path("evidence/local_recovery") / source.relative_to(base))
                if not raw:
                    continue
                if source.suffix == ".jsonl":
                    name = source.parent.name
                    tag = "group02_torque" if "torque" in name else "group03_recovery"
                    self.updates(source, tag, "local-" + name, raw, "local exploration")
        # Every local adjustment/failed experiment gets an explicit folder, including non-PPO probes.
        for directory in sorted((base / "reports").iterdir()):
            if not directory.is_dir() or directory.name == "figures":
                continue
            tag = "group02_torque" if "torque" in directory.name else "group03_recovery"
            refs = [x["archive_path"] for x in self.origins if x["source"].startswith(str(directory) + "/")]
            if not refs:
                continue
            folder = self.root / GROUPS[tag] / "adjustment_rounds" / directory.name
            dump(folder / "evidence.json", {"original_experiment": directory.name, "evidence": refs, "classification": "Historical local development; preserve failures, do not infer a controlled causal effect", "source_snapshot": "evidence/local_recovery/scripts"})
            (folder / "README.md").write_text(f"# {directory.name}\n\n原实验的配置、启动、源码及结果索引见 [evidence.json](evidence.json)。未保存的参数或视频记为缺项，不能从最终配置倒推。此目录保留原名称；其中 v1/v2 等是组内尝试名，不是用户定义的四组编号。\n")

    def finish(self):
        dump(self.root / "provenance/source_files.json", self.origins)
        dump(self.root / "provenance/exclusions.json", self.excluded)
        dump(self.root / "provenance/metrics_sources.json", self.metrics_files)
        for name, rows in [("update_index.csv", self.rounds), ("evaluation_index.csv", self.evaluations)]:
            with (self.root / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
                writer.writeheader()
                writer.writerows(rows)


def seal(root: Path):
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and str(path.relative_to(root)) not in {"archive_manifest.json", "verification.json"}:
            data = path.read_bytes()
            files.append({"path": str(path.relative_to(root)), "sha256": sha(data), "bytes": len(data)})
    dump(root / "archive_manifest.json", {"format": "sidemove-research-archive-v1", "files": files})


def verify(root: Path, ffmpeg: str | None = None):
    manifest = json.loads((root / "archive_manifest.json").read_text())
    expected = {e["path"] for e in manifest["files"]}
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and str(p.relative_to(root)) not in {"archive_manifest.json", "verification.json"}}
    if expected != actual:
        raise AssertionError(f"Missing/unlisted files: {expected ^ actual}")
    for entry in manifest["files"]:
        data = (root / entry["path"]).read_bytes()
        assert len(data) == entry["bytes"] and sha(data) == entry["sha256"], entry["path"]
    checked = 0
    source_cache = {}
    for record in csv.DictReader((root / "update_index.csv").open()):
        raw = record["raw_metrics"]
        if raw not in source_cache:
            source_cache[raw] = {}
            lines = gzip.decompress((root / raw).read_bytes()).splitlines(keepends=True)
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    source_cache[raw][number] = json.loads(line)
                except json.JSONDecodeError:
                    if number != len(lines) or line.endswith(b"\n"):
                        raise
        original = source_cache[raw][int(record["source_line"])]
        stored = json.loads((root / record["record_path"]).read_text())
        assert stored["record"] == original, record["record_path"]
        assert (root / stored["run_context"]).is_file()
        checked += 1
    videos = []
    ffmpeg = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Video verification requires ffmpeg on PATH or --ffmpeg /path/to/existing/binary")
    for path in sorted(root.rglob("*.mp4")):
        decoded = subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-progress", "pipe:1", "-nostats", "-f", "null", "-"], capture_output=True, text=True, check=True)
        progress = dict(line.split("=", 1) for line in decoded.stdout.splitlines() if "=" in line)
        assert int(progress["frame"]) > 0 and progress["progress"] == "end"
        videos.append({"path": str(path.relative_to(root)), "full_video_decoded": True, "decode_progress": progress})
    result = {"pass": True, "files_verified": len(expected), "updates_replayed_against_raw_log": checked, "videos": videos, "ffmpeg_version": subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0], "scope": "Artifact integrity/record replay/full video decode, not new training, independent task evaluation or causal validation"}
    dump(root / "verification.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "videos"}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--server-snapshot", type=Path)
    p.add_argument("--local-recovery", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--ffmpeg", help="Existing binary for full video decoding; no environment changes")
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    if args.verify:
        verify(args.output, args.ffmpeg)
    elif args.seal:
        seal(args.output)
    else:
        if not args.server_snapshot or not args.local_recovery:
            p.error("Build requires both frozen inputs; live training directories are never modified")
        archive = Archive(args.output)
        archive.server(args.server_snapshot)
        archive.local(args.local_recovery)
        archive.finish()
        print(json.dumps({"update_records": len(archive.rounds), "evaluations": len(archive.evaluations), "copied_sources": len(archive.origins)}))


if __name__ == "__main__":
    main()
