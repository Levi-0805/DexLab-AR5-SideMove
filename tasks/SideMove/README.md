# SideMove

Move a 1 kg, 345 × 640 × 125 mm box off the right side of a table with two dexterous hands. Coordinates are +X forward, +Y left and +Z up. Moving right decreases Y. The table top is 550 mm high; the nominal right edge is Y = −120 mm.

| Skill | Behavior | Status |
| --- | --- | --- |
| [Stage1 Probe](Stage1Probe/README.md) | Left hand pushes; right hand receives underneath; stabilize with the box center of mass beyond the table edge | Validated R7 PPO recipe |
| [Stage2 Probe](Stage2Probe/README.md) | Lower the right hand, let gravity open the left gap, insert the left fingers under the box | Archived PPO policy: 2,048/2,048 fresh-DR successes |
| Stage3 | Coordinated bilateral lift and hold | Planned after isolated Stage2 validation |
| [Reference](Reference/README.md) | Rule-controlled physical demonstration of the complete route | Deterministic feasibility example |

Probes are trained separately with ordinary PPO. A three-dimensional stage one-hot is supplied to both actor and critic: `[1,0,0]`, `[0,1,0]`, `[0,0,1]`. Joint multi-skill bank replacement, LHTB and learned skill scheduling are not part of these probes.

The box remains a free rigid body after reset. Task progress must arise from gravity and actual robot contacts. Relative hand targets and contact classification use the **current box translation and rotation**. Contact rewards distinguish the underside from the side wall and exclude thumb contacts from long-finger underside counts.
