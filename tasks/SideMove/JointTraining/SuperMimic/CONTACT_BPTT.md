# Native contact replay and Open BPTT trials

The Open experiment tests whether an actual update to a policy through a learned dynamics model improves its return and 15-control-step hold in PhysX. The start policy and native value functions come from the pure BPTT U4000 checkpoint. A frozen PPO reference provides native trajectories for supervised dynamics fitting and a control for checking whether a chosen actuator slew rate permits the skill. Every candidate actor update differentiates an imagined return. Its initial states and value targets come from the bounded BPTT policy's own native trajectories.

The RTX 4090 study records the controller feasibility tests, native paired estimates, and the short joint run. [November 19 measurements](../../../../reports/SideMoveWMBPTT/CONTACT_REPAIR.md)

## Run one paired intervention

Use the Isaac Lab Python environment, the SideHold-v2 reset bank, the pure BPTT checkpoint and the matching frozen reference PPO checkpoint. The collector accepts a full reference checkpoint or a gzipped checkpoint containing its actor, normalizer, iteration and manifest. Set `PARENT`, `TEACHER` and `RUN` to the two checkpoint paths and a new output directory.

```bash
cli=scripts/side_move/contact_bptt.py
python "$cli" collect --headless --checkpoint "$PARENT" --teacher "$TEACHER" --output "$RUN/archive"
python "$cli" fit --checkpoint "$PARENT" --data "$RUN/archive/data.pt" --width 2048 --output "$RUN/fit"
python "$cli" propose --checkpoint "$PARENT" --data "$RUN/archive/data.pt" --model "$RUN/fit/model.pt" \
  --horizon 16 --bootstrap 0 --output "$RUN/proposal"
python "$cli" evaluate --headless --checkpoint "$PARENT" --sign 0 --output "$RUN/validation/base"
for direction in 1 -1; do
  python "$cli" evaluate --headless --checkpoint "$PARENT" --candidate "$RUN/proposal/candidate.pt" \
    --sign "$direction" --output "$RUN/validation/w2048-h16-b0-$direction"
done
python scripts/side_move/compare_contact_bptt.py --trials "$RUN/validation" --tags w2048-h16-b0 \
  --output "$RUN/validation-summary.json"
```

The default control interval is 20 ms. The contact recipe limits the arm and hand target increments to 0.08 radians per control in Push and Open. The early, more restrictive experiment is reproduced by adding `--arm-step .03 --hand-step .05` to every pilot command. Each set of limits needs its own archive and fitted dynamics. For the teacher control, use `evaluate --checkpoint "$PARENT" --teacher "$TEACHER" --sign 0 --reference-control bounded` or `--reference-control absolute` with a fresh output directory and `--headless`. Use `--absolute-parent` with `--sign 0` to replay the original BPTT controller.

The 512-world collector records successes, near contacts and real losses of support. Each world belongs to one collection mode. Some frozen reference rollouts switch to BPTT after a real gate or contact. The switch generates examples of losing contact from a qualified approach. The archive stores the native actions, motor targets, measurements and episode boundaries. The model adds the signed underside contact centroids and left upward force to its physical state. The models with three 1024- or 2048-unit layers train for the same 1,200 optimizer steps on the same split. Both use separate Push/Open batches in a shared model.

A content hash assigns each reset to dynamics training, dynamics validation or policy validation. The 512 official Open starts are excluded from all three repair splits. Validation replays real action sequences for 1, 8 and 16 steps and checks physical gate predictions against observed labels. The balanced validation set contains successful gates, losses, near misses and other negatives. Its false-positive rate describes this mixture. The historical U4000 and reference policies predate these splits.

For the actor, the hard contact gate, latch and dwell counter determine the forward success. Normalized contact, velocity and pose margins supply derivatives around that gate. The native task continues to score the original dense and terminal reward. `--bootstrap` multiplies only the gradient from the terminal value, after the gradient norm cap. Each proposal contains 12 Adam steps and a final trust bound on the executed command change. Mirroring reverses the same parameter displacement. The measured positive and negative command RMS values are stored in `proposal.json`. For a controller ablation, `propose --absolute-policy` uses the original BPTT actor's deterministic native cohort for starts and critic targets. The candidate records its controller. Use `evaluate --absolute-parent --sign 0` for its matching baseline. The same fitted dynamics can serve both controllers because all archived training actions represent actual commanded targets. To compare which initial states supply a gradient, `propose --contact-starts` balances the bounded learner's own stable-contact, recent-loss, open and other states.

For final testing, repeat the baseline and both signs with `--fold test --num-envs 512` and use a separate directory. The paired comparator verifies the initial physics hash, fixture order, checkpoint and candidate. It reports bootstrap intervals over distinct fixtures. Validation selects by native successes, episodes reaching the complete gate, mean maximum dwell, then the smaller of the two lower confidence limits for return improvement over zero and reverse. The fixed-horizon study compares three terminal-value gradient weights (0, 0.25 and 1) for both widths. On the selected pair, change only the horizon to 8 and 32 for the follow-up.

## Four-skill joint learner

```bash
python scripts/side_move/joint.py train --task wm-bptt-contact --headless \
  --contact-data "$RUN/archive/data.pt" --contact-model "$RUN/fit/model.pt" --output "$RUN/joint"
```

This command initializes four new actors and native critics. The optional 2048-wide model checkpoint initializes only dynamics. Each early-skill model batch draws from current experience and the persistent archive. Actor and critic training use the live learner. The native early-skill gate audit requires both positive and negative validation examples, recall of at least 0.80 and a false-positive rate of at most 0.15 to release the corresponding actor update. The later skills retain their original controller and training path. A resumed joint run uses the same archive and its recorded sampler state. Native stage and full-chain evaluations measure learning speed at a chosen threshold.
