# DexLab-AR5 / Hybrid

This branch trains **Task-Specific Control (TSC)** to schedule four frozen
**Basic Behaviour Control (BBC)** policies from SideMove Joint Training. The
4090 joint learner is archived on `main`; Hybrid development does not modify
either remote learner or the 4090 inference service.

See [SideMove / Hybrid](tasks/SideMove/Hybrid/README.md) for the algorithm
choice, reference papers, fixed whole-task reward, direct execution
contract, verification results and deployment. TSC now selects a BBC directly
using four discrete Q outputs. Start a fresh local TSC with:

```bash
python scripts/side_move/hybrid.py train --headless --device cuda:0 \
  --config configs/SideMoveHybrid.json --num-envs 1024 \
  --output outputs/sidemove/hybrid/direct-v2/train
```

BBC weights are pretrained and immutable; the TSC starts from random weights.
No rule scheduler, demonstration loss, or joint-policy fine-tuning trains TSC.

Simulation tasks for the fixed-base AR5 dual arm robot and ZWHAND-B06 dexterous hands. Policies command 26 **absolute joint positions relative to model zero**: left arm 7, left hand 6, right arm 7, right hand 6. Twenty additional joints retain the asset's PhysX mimic constraints.

## Tasks

| Task | Purpose | Entry point |
| --- | --- | --- |
| [SmallBoxHolding](tasks/SmallBoxHolding/README.md) | Bilateral lift and 3-second hold of a small box | `scripts/train.py` |
| [SideMove](tasks/SideMove/README.md) / [Stage1 Probe](tasks/SideMove/Stage1Probe/README.md) | Left push, right underside reception, stable center of mass beyond the table edge | `scripts/side_move/stage1_probe.py` |
| [SideMove](tasks/SideMove/README.md) / [Stage2 Probe](tasks/SideMove/Stage2Probe/README.md) | Right lowering, natural gap and left underside insertion; archived U200 policy | `scripts/side_move/stage2_probe.py` |
| [SideMove / Stage3 Probe](tasks/SideMove/Stage3Probe/README.md) | Archived V1 U500 lift with palm-or-thumb side support | `scripts/side_move/stage3_probe_v1_side.py` |
| [SideMove / Stage4 Probe](tasks/SideMove/Stage4Probe/README.md) | Archived U400 policy; complete 3-second holding on two independent fresh-DR tests | `scripts/side_move/stage4_probe.py` |
| [SideMove / Joint Training](tasks/SideMove/JointTraining/README.md) | Four independent LHTB-style PPO learners, online reset banks and physical rule handoffs; training on 4070 | `scripts/side_move/joint.py` |
| [SideMove / Hybrid](tasks/SideMove/Hybrid/README.md) | Discrete Double DQN selects one of four frozen BBCs with direct execution | `scripts/side_move/hybrid.py` |
| [SideMove Reference](tasks/SideMove/Reference/README.md) | Physical rule controller demonstrating the full three-stage route | `scripts/side_pivot_reference.py` |

Each probe is an independent experiment. Stage1 uses one fixed reward recipe and ordinary PPO from random network weights. The local experimental fast variant is separate from this published 50 Hz R7 recipe.

## Installation

Use a configured **Isaac Sim 5.1 / Isaac Lab 0.47.2 / Python 3.11 / PyTorch 2.7** environment. The robot USD base asset is stored with Git LFS.

```bash
git clone git@github.com:jiamandu/DexLab-AR5.git
cd DexLab-AR5
git lfs pull
python -m pip install -e .
python -m pytest -q
```

Run commands using the Python interpreter from that Isaac Lab environment. Task READMEs contain complete bank, validation, training and evaluation commands. Runtime banks, checkpoints and logs are generated locally and excluded from Git.

## Robot and physics

Joint limits, linkage ratios and provenance are in `assets/AR5/joint_config.json` and `assets/AR5/provenance.json`. Physics runs at 300 Hz; these tasks use 50 Hz control. Action scales, exploration budgets and reward definitions are task specific. Motor targets use `clamp(action * scale, joint_limits)` without target integration. Initial ready postures can initialize the output bias without changing this zero-offset mapping.

The simulation retains the supplied asset's collision configuration and uses gravity compensation. B06 effort limits are simulation placeholders rather than calibrated hardware specifications. See each task's validation scope before interpreting a success rate.

## License

Training code is MIT. SmallBoxHolding derives from [DexLab-OpenArm](https://github.com/jiamandu/DexLab-OpenArm). B06 asset licensing is included in `assets/AR5/B06-LICENSE`; robot asset provenance is recorded alongside the assets.
