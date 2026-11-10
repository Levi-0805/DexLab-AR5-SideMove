# Stage3 V2 handoff correction

The V2 reset change was too large. Describing it as **Stage2-compatible was incorrect**. It preserved roughly similar box-to-table geometry, while moving the table and box relative to the fixed robot base and precompleting palm closure and table unloading. V2 is stopped and preserved at **U100 / 13,107,200 samples** as an auxiliary experiment.

## Quantified difference

The audit compares 128 actual successful endpoints from the archived Stage2 U200 policy with 128 V2 bank states. Each group is restored with its captured joint positions, velocities, motor targets, box/table state and DR parameters. Contacts are measured after 20 ms and 500 ms of native physics while holding those motor targets. The [full receipt](../../../reports/SideMoveStage3-handoff-audit.json) records both time points and the stored-state comparison.

| Quantity | Actual Stage2 endpoints | V2 starts |
| --- | --- | --- |
| Mean box Y after 500 ms | −164.2 mm | −9.7 mm |
| Mean table Y | 200.3 mm | 360.5 mm |
| Box COM beyond table edge | 44.5 mm | 50.2 mm |
| Left underside gap | 35.1 mm | 34.8 mm |
| Mean tilt | .1245 rad | .1248 rad |
| Left/right palm normal load | **0 / 0 N** | **75.3 / 35.5 N** |
| Left/right long-finger underside load | 2.21 / 4.52 N | 14.06 / 6.01 N |
| Table support load | **16.65 N** | **0.005 N** |
| Necessary static Stage2 terminal conditions | **128/128 pass** | **0/128 pass** |

The static check omits unavailable original opening history and right-hand lowering reference, so passing it is necessary but not sufficient for complete Stage2 success. V2 fails even this check: **all 128 starts fail the required table-support condition**. The actual endpoint collection separately certifies successful Stage2 policy episodes.

Stored-state comparison shows approximately **155 mm box relocation** and **160 mm table relocation** along Y. The robot base was not translated, so this changes the actual workspace rather than merely changing coordinates. Arm motor targets differ substantially: left/right RMS changes are approximately **20/33 degrees**, with the right seventh joint changing about **49 degrees**. Thumb and finger targets also change to an already clamped grasp.

The similar COM offset, gap and tilt do not establish handoff compatibility. In particular, V2's initial gate explicitly requires existing bilateral palm contact, which the measured Stage2 endpoints do not have. This turns a required downstream behavior into a reset prerequisite. Strong palm-force statistics from V2 therefore do not show that Stage3 learned to close the palms after Stage2.

## What changed in the reward

V2 also introduced meaningful reward changes: a 45-to-10 mm palm approach scale, palm-normal alignment, a small wrist-margin preference, fore-aft shaping beyond 20 mm, and weaker-contact gates on lift income. Complete success requires both real palms, bilateral long-finger support, 65 mm actual lift and a fixed 0.5-second dwell. These changes can be reviewed independently; they have **not** been validated as a solution from the real Stage2 endpoint distribution.

## Correct interface constraint

Stage3 resets must come from actual successful Stage2 terminal states, preserving joint positions, velocities and targets, box pose/velocity, table pose and DR parameters. Both palms are allowed to have zero initial load. Table repositioning, arbitrary arm reconfiguration and an injected completed grasp cannot substitute for the handoff.

To obtain more diversity, collect new successful Stage2 policy episodes under DR. Synthetic perturbations must remain inside the full Stage2 success conditions, including their history-dependent parts. Palm closure, unloading and any needed wrist reconfiguration then belong to the Stage3 episode itself.

Historical V2 code, seed bytes and checkpoints are retained for reproducibility. The seed file's original compatibility label is superseded by this audit. Stage2 and Stage4 archives remain intact.
