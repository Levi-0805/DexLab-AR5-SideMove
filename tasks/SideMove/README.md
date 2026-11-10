# SideMove

Move a 1 kg, 345 × 640 × 125 mm box off the right side of a table with two dexterous hands. Coordinates are +X forward, +Y left and +Z up. Moving right decreases Y. The table top is 550 mm high; the nominal right edge is Y = −120 mm.

| Skill | Behavior | Status |
| --- | --- | --- |
| [Stage1 Probe](Stage1Probe/README.md) | Left hand pushes; right hand receives underneath; stabilize with the box center of mass beyond the table edge | Validated R7 PPO recipe |
| [Stage2 Probe](Stage2Probe/README.md) | Lower the right hand, let gravity open the left gap, insert the left fingers under the box | Archived PPO policy: 2,048/2,048 fresh-DR successes |
| [Stage3 Probe](Stage3Probe/README.md) | Bilateral lift with palm-or-thumb side support; fixed 0.5-second dwell | V1 U500 archived; isolated reproduction preserved at U460 |
| [Stage4 Probe](Stage4Probe/README.md) | Sustained airborne holding; fixed 3-second dwell | Archived U400 PPO policy: 2,048/2,048 on each of two fresh-DR seeds |
| [Joint Training](JointTraining/README.md) | Continuous four-skill scheduling, inverse-success resets and policy-state reservoirs | Training four private PPO learners on RTX 4070 Ti SUPER |
| [Reference](Reference/README.md) | Rule-controlled physical demonstration of the complete route | Deterministic feasibility example |

Probes are trained separately with ordinary PPO. Archived Stage1/2 policies retain their original three-dimensional stage labels. New Stage3/4 networks use four-dimensional labels, respectively `[0,0,1,0]` and `[0,0,0,1]`, in both actor and critic. These are independent policies; joint multi-skill bank replacement, LHTB and learned scheduling are not part of the probes.

Stage2 is archived with a measured 2,048/2,048 fresh-DR success result. Stage4 is archived with 2,048/2,048 complete holding successes on each of two independent seeds. Stage3 selects the original V1 lift, correcting success to accept actual palm or thumb side-wall support while retaining long-finger underside support and the 0.5-second dwell. U500 passes 2,048/2,048 fresh-DR episodes under this criterion. Fresh training reuses the original V1 fixture-0 DR bank. The stricter V3 palm-acquisition experiment remains historical, with its own exact Stage2-terminal pool. V2's relocated, already clamped reset family remains withdrawn after its [handoff audit](Stage3Probe/HANDOFF_AUDIT.md).

The box remains a free rigid body after reset. Task progress must arise from gravity and actual robot contacts. Relative hand targets and contact classification use the **current box translation and rotation**. Contact rewards distinguish the underside from the side wall and exclude thumb contacts from long-finger underside counts.
