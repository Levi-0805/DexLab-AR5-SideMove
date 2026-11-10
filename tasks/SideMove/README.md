# SideMove

Move a 1 kg, 345 × 640 × 125 mm box off the right side of a table with two dexterous hands. Coordinates are +X forward, +Y left and +Z up. Moving right decreases Y. The table top is 550 mm high; the nominal right edge is Y = −120 mm.

| Skill | Behavior | Status |
| --- | --- | --- |
| [Stage1 Probe](Stage1Probe/README.md) | Left hand pushes; right hand receives underneath; stabilize with the box center of mass beyond the table edge | Validated R7 PPO recipe |
| [Stage2 Probe](Stage2Probe/README.md) | Lower the right hand, let gravity open the left gap, insert the left fingers under the box | Archived PPO policy: 2,048/2,048 fresh-DR successes |
| [Stage3 Probe](Stage3Probe/README.md) | Coordinated bilateral lift with both real palms loaded; fixed 0.5-second dwell | V1/V2 stopped; V2 handoff compatibility claim withdrawn after audit |
| [Stage4 Probe](Stage4Probe/README.md) | Sustained airborne holding; fixed 3-second dwell | Archived U400 PPO policy: 2,048/2,048 on each of two fresh-DR seeds |
| [Reference](Reference/README.md) | Rule-controlled physical demonstration of the complete route | Deterministic feasibility example |

Probes are trained separately with ordinary PPO. Archived Stage1/2 policies retain their original three-dimensional stage labels. New Stage3/4 networks use four-dimensional labels, respectively `[0,0,1,0]` and `[0,0,0,1]`, in both actor and critic. These are independent policies; joint multi-skill bank replacement, LHTB and learned scheduling are not part of the probes.

Stage2 is archived with a measured 2,048/2,048 fresh-DR success result. Stage4 is archived with 2,048/2,048 complete holding successes on each of two independent seeds. Stage3 V1 learned lifting but stalled at right-palm contact. V2 substituted relocated, already clamped starts and is stopped after a [handoff audit](Stage3Probe/HANDOFF_AUDIT.md). Its 32/32 native checks concern that auxiliary task; they do not validate a Stage2-to-Stage3 handoff. Future Stage3 training must retain actual Stage2 terminal states.

The box remains a free rigid body after reset. Task progress must arise from gravity and actual robot contacts. Relative hand targets and contact classification use the **current box translation and rotation**. Contact rewards distinguish the underside from the side wall and exclude thumb contacts from long-finger underside counts.
