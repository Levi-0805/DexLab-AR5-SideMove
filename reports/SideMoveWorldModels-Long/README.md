# Long continuation: three WM configurations on two GPUs

The U200 pilot is **not a convergence test**. Its zero successes in the first
three skills do not establish that WM+BPTT is ineffective. The historical PPO
timeline shows why a longer observation window is necessary. The pilot artifacts
remain unchanged in `../SideMoveWorldModels-4070/`.

The three learners were stopped by request during phase 5 on November 18. The final checkpoints preserve 3,100 shared, 3,595 full-private and 2,642 matched-private updates. Every most recent full-chain evaluation scored 0/256. The [follow-up experiment](../SideMoveJointPPORepair/README.md) uses these results as a reference.

## Configurations

| ID | World models | Hidden widths | Total WM parameters |
| --- | ---: | --- | ---: |
| `shared` | One shared model, balanced stage sampling | 1024/1024/1024 | 2,692,348 |
| `private` | One complete independent model per skill | Four times 1024/1024/1024 | 10,769,392 |
| `matched` | Independent models with approximately matched aggregate capacity | Four times 448/448/448 | 2,735,344 |

The matched condition has 1.60% more WM parameters than shared. All use the same
compact Actor input dimensions, 4096 worlds, eight real steps/update, batch size,
16 **total** fitting batches/update, critic targets, exploration and native task.
Parameter/normalizer/Adam ownership differs by model scope. This does not isolate
weight sharing from normalization sharing by itself.

All three ran the fixed-data experiment with three fitting seeds. The previous
online U200 pilot covered only `shared` and `private`. They now resume from their
U200 checkpoints; `matched` starts its online run from the same initialization
recipe/seed. Timelines retain the first two arms' pilot samples and time.

Only `updates` and `max_hours` are extended in the copied continuation seeds.
`extend_world_model_budget.py` preserves and verifies all model/policy/critic
weights, Adam state, moments, counters, bank and RNG after a save/load round trip.
The original pilot checkpoints remain immutable. Replay and simulator state
refill/restart under the existing resume contract.

## Parallel allocation and duration

The controller runs three actual learners, one on the 4070 Ti SUPER and two
concurrently on the local 5060 Ti (16 GB each GPU). The initial assignments are:

| Two-hour phase | 4070, solo | 5060, concurrent |
| --- | --- | --- |
| 1 | `private` | `shared`, `matched` |
| 2 | `shared` | `matched`, `private` |
| 3 | `matched` | `private`, `shared` |

The rotation repeats, for at most 12 phases (24 additional training hours per
condition, plus validation/transfer/startup overhead). The runtime cap is 28
learner hours to allow checkpoint and evaluation overhead. There is no stop
condition based on an early zero success rate. Every three phases, all workers
checkpoint and three frozen policies are validated in fresh processes on the
**same 4070**, with matched physical/task input hashes. If all three native full
chains reach 99%, the experiment can end early.

Report success versus real transitions, cumulative learner/process time,
hardware allocation, and shared/solo GPU exposure. Raw wall times on two different
GPUs or under different contention are not architecture speed comparisons. Equal
hardware exposure occurs only after complete rotation cycles. Normal scheduled
resumes retain optimization state but restart replay/simulation; this limitation
also belongs in the interpretation.

Live status and checkpoints are outside Git:

- Controller: `/home/jiamandu/dexlab-ar5-experiments/wm-long-20261117/cluster-status.json`
- Local learners: the same root's `phase-XX/{shared,private,matched}/`
- 4070 learners: `/home/d123/dexlab-ar5-experiments/wm-long-20261117/phase-XX/...`
- Controller service: `ar5-wmlong-controller.service`
- Worker services: `ar5-wmlong-pXX-<configuration>.service`

The local robot base USD initially contained only its Git LFS pointer. It was
hydrated from the identical 4070 asset and verified against the pointer's SHA256
`6db4efd6c08c0dfb8f21784f91a0b8f5d8ee54886990d415de4a670cce5e891e`.
Those initial local attempts failed before any parameter update. The bank and
all checkpoint runtime-source hashes match across hosts.

## Original 4070 PPO timing

Source: `sidemove-joint-sidehold-random-20261111-v1/training`. Analyze deterministic
native `eval-N.json`, not noisy evaluation or adaptive reset-bank training rates.
Repair the legacy elapsed reset at U3221. Since legacy evaluation files omit
completion time, report an interval between pre-evaluation metrics and the next
iteration start. This interval is not the exact first crossing time.

| Skill | First recorded validation >=90% | Recorded process-time interval |
| --- | ---: | ---: |
| Hold | U100, 465/512 | 0.55–0.68 h |
| Open/Insert | U200, 471/512 | 1.24–1.37 h |
| Lift | U200, 509/512 | 1.24–1.37 h |
| Push/Receive | U1700, 506/512 | 11.57–11.70 h |

Push/Receive first exceeds 1% at U1500 (75/512, 10.14–10.28 h). The first recorded
full-chain >=99% occurs at U1700. PPO U200 contains 52,428,800 real training
transitions; WM U200 contains 6,553,600, equivalent to **PPO U25**, not PPO U200.
Holding's early high conditional success therefore cannot be used to declare
the other skills failed after a 22-minute WM pilot.

![Original PPO skill learning timeline](ppo-learning-timeline.png)

`ppo-reference/ppo-timeline.json` and CSV retain every recorded milestone, counts,
sample totals, timestamp bounds and source checksums. The historical PPO uses
the original actor inputs. It is context for the original full pipeline, not an
algorithm-only controlled comparison with the compact-input WM policies.

## Reuse of one world model across tasks

- [SuperMimic](https://arxiv.org/abs/2610.28480v2) reuses common humanoid dynamics
  across many motions; its Appendix B extends the same dynamics to goal
  interfaces with their own objectives/critics. This is shared physical dynamics,
  not a separate model for every reference motion.
- [PWM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/240ea1741b205ea295721d55184ac43b-Abstract-Conference.html)
  pretrains a task-conditioned multi-task world model and extracts task policies
  with first-order gradients. It demonstrates reuse across an 80-task setting and
  is directly relevant to shared WM+BPTT.
- [TD-MPC2, ICLR 2024](https://arxiv.org/abs/2310.16828) trains one agent across
  80 tasks spanning domains, embodiments and action spaces. It supports model
  reuse across different tasks, but its trajectory optimization/planning differs
  from this BPTT actor update.
- [Mixture-of-World Models](https://arxiv.org/abs/2602.01270) uses a shared backbone
  plus task-conditioned experts. It is a modular middle ground, not a completely
  shared monolithic model.

These results establish that sharing can work, not that it must work in AR5.
Long native learning curves and common evaluation are needed to assess task
interference, exploration and gradient usefulness here.
