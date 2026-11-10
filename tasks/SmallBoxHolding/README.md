# SmallBoxHolding

Lift a 200 g, 210 × 255 × 185 mm box and hold it for 3 seconds with both hands. The table top is 380 mm high; the box center moves from `[.40,0,.4725]` to `[.40,0,.5725]` m. This task is independent of SideMove.

```bash
python scripts/train.py --headless --num-envs 16 --smoke --log-dir logs/smoke
python scripts/train.py --headless --task SmallBoxHolding --num-envs 1024 --updates 3000
```

Two 3×256 ELU actors each command one side's 13 absolute joint targets; a shared privileged critic trains the team. Actor/critic observations have 150/172 dimensions. Physics/control run at 300/50 Hz with gravity compensation. The reset, control and PPO contracts are in `configs/SmallBoxHolding.json`, `ar5/tasks/small_box_holding.py` and `ar5/ppo.py`.

The hold curriculum increases from 0.5 to 1, 2 and 3 seconds. Formal selection evaluates fresh full-DR episodes using the complete 3-second condition. Success requires bilateral contact, more than 70 mm whole-box clearance, less than 30 mm goal error, less than 10 degrees tilt, low speed and low robot-table contact force. Curriculum success is not the final 3-second success rate.

Task parameters derive from [DexLab-OpenArm](https://github.com/jiamandu/DexLab-OpenArm). Existing qualification and startup reports are in `reports/`. Asset provenance and uncalibrated B06 simulation effort assumptions are in `assets/AR5/provenance.json`.
