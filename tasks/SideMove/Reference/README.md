# SideMove / Physical Reference

The rule controller in `scripts/side_pivot_reference.py` demonstrates the complete left-push → gravity gap opening → left insertion → bilateral lift sequence with a free 1 kg box. It commands robot joints only; after initialization it does not prescribe box pose, velocity or external force.

The selected deterministic example produced a 42.71 mm natural left gap, four loaded underside fingers per hand, and at least 104.13 mm whole-box clearance during its final 3-second hold. Palm side-wall normal load remained zero, so the complete requested palm-against-wall grasp was not qualified. This single physical example is not a DR success rate or an RL policy.

Parameters and validation artifacts are in [`docs/reference/side-pivot-20261109/`](../../../docs/reference/side-pivot-20261109/). The existing [detailed reference report](../../../docs/SidePivotReference.md) includes the original replay and validation commands. The reference may inform reset geometry and independent feasibility checks; it is not used as an action teacher for probe PPO.
