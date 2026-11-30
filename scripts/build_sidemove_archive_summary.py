#!/usr/bin/env python3
"""Index and explain a frozen archive; no model loading, training or new evaluation."""
import argparse
import csv
import difflib
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from archive_sidemove_research import GROUPS, dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--desktop", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    args = parser.parse_args()
    root = args.archive
    origins = json.loads((root / "provenance/source_files.json").read_text())

    def copy(source, dest):
        data = source.read_bytes()
        path = root / dest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        origins.append({"source": str(source), "archive_path": str(dest), "source_sha256": hashlib.sha256(data).hexdigest(), "source_bytes": len(data), "stored_sha256": hashlib.sha256(data).hexdigest()})

    attachments = {
        "group02-GPU6-first-round": ["5号卡_当前改进策略_自主执行复测"],
        "group03-GPU6-Ultra": ["第三版_6号卡Ultra_第5073轮_仿真执行视频", "第三版_6号卡Ultra_第5073轮_5成功3失败_案例合集"],
        "group04-expanded-workspace": ["第四版_箱子位置范围扩大_仿真演示"],
    }
    for group in set(GROUPS.values()):
        videos = []
        for stem in attachments.get(group, []):
            for suffix in [".mp4", ".json"]:
                source = args.desktop / (stem + suffix)
                dest = Path(group) / "videos" / source.name
                copy(source, dest)
            videos.append({"video": stem + ".mp4", "receipt": stem + ".json", "provenance": "Historical captured simulation replay; see receipt for checkpoint, selection, outcome and playback speed"})
        dump(root / group / "videos/index.json", {"videos": videos, "missing": "No per-update video exists for most historical updates; do not treat the available selected clips as a population success estimate."})

    group3 = root / "group03-GPU6-Ultra"
    for name in ["第三版_6号卡Ultra_抬升改进与持续训练实验报告.pdf", "第三版PPO抬升卡顿_参数级检修单.pdf", "第三版PPO抬升卡顿_参数级检修单.txt", "第三版PPO抬升卡顿_参数对照与源码索引.json"]:
        copy(args.desktop / name, Path("group03-GPU6-Ultra/breakthrough") / name)
    copy(args.desktop / "SideMove_RobustPose_v1_鲁棒模型设计与初步验证.pdf", "group04-expanded-workspace/design/SideMove_RobustPose_v1_鲁棒模型设计与初步验证.pdf")

    # Bind the parameter checklist to its eight concrete source files, rather than only prose.
    checklist = json.loads((args.desktop / "第三版PPO抬升卡顿_参数对照与源码索引.json").read_text())
    checks = []
    for name, item in checklist["source_files"].items():
        source = Path(item["local_path"])
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        assert actual == item["sha256"], name
        dest = Path("group03-GPU6-Ultra/breakthrough/code") / name
        copy(source, dest)
        checks.append({"name": name, "sha256": actual, "matches_historical_checklist": True, "path": str(dest)})
    dump(group3 / "breakthrough/source_check.json", checks)

    fields = [
        ("Lift actor LR", "5e-5", "3e-6", "约降低16.7倍"),
        ("Hold actor LR", "1e-5", "3e-6", "约降低3.3倍"),
        ("Lift/Hold min actor LR", "5e-6 / 5e-7", "1e-8 / 1e-8", "runner真实生效值"),
        ("epochs", "5", "3", "减少每批重复更新"),
        ("target KL", ".025", ".02", "KL保护原已存在，并非新增机制"),
        ("trained stages", "Push/Insert/Lift/Hold", "Lift/Hold", "保留前两阶段权重"),
        ("reset stage probabilities", "见原始runner", ".10/.10/.50/.30", "不同于Push内部40%初态课程"),
        ("Lift/Hold start states", "独立阶段库", "合格真实前序库", "连续衔接，不写物体状态"),
        ("actor initialization", "原已训练actor", "motor identity + trajectory BC", "继承与初始化均计入研究经历"),
        ("critic initialization", "原critic", "MC calibrated with new reward", "actor/std/normalization冻结检查"),
        ("Lift reward", "旧object/grasp/stable", "双侧底托与侧撑对齐", "完整公式见参数检修单及代码diff"),
        ("full-chain eval cadence", "每100原训练更新", "每50恢复更新", "同一开发初态库，非新增独立样本"),
        ("num_envs / minibatch / horizon", "4096 / 8192 / 64", "4096 / 8192 / 64", "未改变"),
        ("physical success gates / physics", "原始门槛", "保持", "不以降低门槛解释突破"),
    ]
    with (group3 / "breakthrough/parameter_changes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "before", "after", "interpretation"])
        writer.writerows(fields)
    original = root / "evidence/server/group03_original/ar5/tasks/side_move/joint"
    if not original.exists():
        original = root / "evidence/server/group03_original/Ultra/ar5/tasks/side_move/joint"
    for name in ["ppo.py", "holding.py"]:
        old = original / name
        new = args.recovery / "Ultra/ar5/tasks/side_move/joint" / name
        if old.exists():
            delta = "".join(difflib.unified_diff(old.read_text().splitlines(True), new.read_text().splitlines(True), fromfile="original_snapshot/" + name, tofile="recovery_snapshot/" + name))
            out = group3 / "breakthrough/code_diffs" / (name + ".patch")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(delta)

    # Preserve the original per-revision resume and migration evidence, including reversals.
    for tag, group in GROUPS.items():
        base = root / "evidence/server" / tag
        revisions = set()
        for p in base.rglob("*.json"):
            rel = p.relative_to(base)
            if "resume_history" in rel.parts:
                i = rel.parts.index("resume_history")
                revisions.add(Path(*rel.parts[:i + 2]))
            elif rel.parts[0] == "provenance":
                revisions.add(Path(*rel.parts[:2]) if len(rel.parts) > 2 else rel)
        if not revisions:
            revisions.add(Path("outputs"))
        for revision in sorted(revisions):
            folder = root / group / "adjustment_rounds" / (tag + "--" + "--".join(revision.parts))
            if folder.suffix == ".json":
                folder = folder.with_suffix("")
            evidence = base / revision
            files = [evidence] if evidence.is_file() else sorted(p for p in evidence.rglob("*") if p.is_file())
            dump(folder / "evidence.json", {"source_revision": str(revision), "evidence": [str(p.relative_to(root)) for p in files], "limit": "Original evidence retained. Missing historical code/config bindings are not inferred from current source."})
            (folder / "README.md").write_text(f"# {tag}: {revision}\n\n本次历史调整对应的配置、源码、检查点元数据和结果路径见 [evidence.json](evidence.json)。原始启动、失败、回退记录均保留。\n")

    # Explain each local adjustment against a named frozen reference, not an invented parent.
    baseline = checklist["before_config"]
    for group in set(GROUPS.values()):
        for folder in (root / group / "adjustment_rounds").glob("*"):
            original = args.recovery / "reports" / folder.name
            if not original.is_dir():
                continue
            protocol_path = original / "protocol.json"
            protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
            config = protocol.get("config", {})
            changes = {k: {"frozen_Ultra_2800_config": baseline.get(k, "not recorded"), "this_attempt_declared_config": value} for k, value in config.items() if baseline.get(k) != value}
            dump(folder / "parameter_comparison.json", {"reference": "Frozen Ultra iteration2800, NOT necessarily the immediate parent of this attempt", "changes": changes, "runner_override_warning": "Declared cfg can contain stale inherited fields. Original runner, launch and protocol have precedence; do not infer effective values from cfg alone.", "parent_iteration_declared": protocol.get("parent_iteration"), "guard_fields": {k: v for k, v in protocol.items() if any(s in k for s in ["unchanged", "retained", "trained_stages", "research_source_sha256"])}})
            evidence = json.loads((folder / "evidence.json").read_text())["evidence"]
            text = [f"# {folder.name}", "", "这是原有组内尝试，不是新训练。原 v1/v2 等后缀保留，不改写用户定义的四组编号。", "", f"原协议类型：{protocol.get('kind', protocol.get('profile', '未保存统一描述；见原始结果'))}；原 parent_iteration：{protocol.get('parent_iteration', '未记录')}。", "", "## 参数与思路", "", "[参数比较](parameter_comparison.json)相对冻结 Ultra 第2800轮配置，**不代表相邻尝试的单因素差异**；实际 runner 覆盖与原协议另行核对。", "", "| 参数 | 冻结参考 | 本次声明 |", "|---|---|---|"]
            for key, values in changes.items():
                text.append(f"| {key} | `{values['frozen_Ultra_2800_config']}` | `{values['this_attempt_declared_config']}` |")
            text += ["", "## 原始代码、结果与失败", "", "每个结果保留原分母和作用范围；没有结果文件不视为成功。视频未保存时不补造，现有视频见本组 videos/index.json。", ""]
            for ref in evidence:
                import os
                link = os.path.relpath(root / ref, folder)
                text.append(f"- [{Path(ref).name}](<{link}>)")
            (folder / "README.md").write_text("\n".join(text) + "\n")

    updates = list(csv.DictReader((root / "update_index.csv").open()))
    evaluations = list(csv.DictReader((root / "evaluation_index.csv").open()))
    primary = {}
    for group in sorted({row["group"] for row in updates}):
        selected = []
        for row in updates:
            if row["group"] != group:
                continue
            run, number = row["run_id"], int(row["update"])
            label, role = number, None
            if group.startswith("group01") and run.startswith("server-"):
                role = "original main run"
            elif group.startswith("group02") and run.startswith("server-"):
                role = "restored local history" if run.endswith("--history") else "server continuation"
            elif group.startswith("group03"):
                if run == "server-sidemove--ultra-native-pd":
                    role = "original main run"
                elif run == "local-identity-bc-mc-ppo-native-v2" and number <= 10:
                    role, label = "validated local initializer; hash bound to deployment", 3323 + number
                elif run == "server-ultra-native-pd-lift-recovery-v1":
                    role, label = "server recovery", int(row["global_iteration"])
            elif group.startswith("group04") and run == "server-robust-native-v4":
                role = "main run"
            if role:
                selected.append({"primary_count_label": label, "role": role, "run_id": run, "update": number, "record_path": row["record_path"]})
        selected.sort(key=lambda row: row["primary_count_label"])
        labels = [row["primary_count_label"] for row in selected]
        assert labels == list(range(1, max(labels) + 1)), group
        with (root / group / "primary_lineage.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(selected[0]))
            writer.writeheader()
            writer.writerows(selected)
        primary[group] = {"records": len(selected), "first": labels[0], "last": labels[-1], "no_gaps": True, "scope": "Administrative run count, not independent trajectories or a claim of uninterrupted same-recipe training"}
    dump(root / "provenance/primary_lineage_check.json", primary)
    counts = Counter(x["group"] for x in updates)
    summary = {"snapshot": json.loads((root / "provenance/server_readonly_snapshot.json").read_text())["checked_at"], "update_record_count_including_local_experiments": len(updates), "group_record_counts": dict(counts), "primary_run_labels": sum(v["records"] for v in primary.values()), "evaluation_files_canonical": len(evaluations), "video_count": sum(len(v) for v in attachments.values()), "limitations": ["No training started or changed", "Repeated development evaluation is not independent confirmation", "No per-update historical video or weights invented", "Snapshot is bounded and not atomic across all processes", "Current-source snapshot is not a universal historical source binding"]}
    dump(root / "summary.json", summary)
    dump(root / "provenance/source_files.json", list({item["archive_path"]: item for item in origins}.values()))

    # Plot only original persisted chain results, not inferred interpolation or selected videos.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, group in zip(axes.flat, sorted(set(GROUPS.values()))):
        rows = [r for r in evaluations if r["group"] == group and r["kind"] == "chain" and r["success_rate"]]
        for run in sorted({r["run_id"] for r in rows}):
            points = sorted([r for r in rows if r["run_id"] == run], key=lambda r: int(r["global_iteration"]))
            ax.plot([int(r["global_iteration"]) for r in points], [float(r["success_rate"]) for r in points], ".-", label=run, markersize=3)
        ax.set(title=group, xlabel="Persisted update (global for group 3)", ylabel="Development full-chain success", ylim=(-.03, 1.03))
        ax.grid(alpha=.25)
        ax.legend(fontsize=6)
        if group == "group03-GPU6-Ultra":
            ax.axvline(3323, color="black", linestyle="--", alpha=.5)
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures/four_groups_history.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
