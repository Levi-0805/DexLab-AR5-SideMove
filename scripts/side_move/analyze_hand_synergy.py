"""Export physical four-finger demonstrations and audit the exploratory tests."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--runs', type=Path, default=ROOT/'outputs/robust_v4/hand-synergy')
p.add_argument('--report', type=Path, default=ROOT/'reports/SideMoveHandSynergy/2026-11-30')
a = p.parse_args()
a.report.mkdir(parents=True, exist_ok=True)
export = a.runs/'dataset'
export.mkdir(exist_ok=True)
published = a.report/'data'
published.mkdir(exist_ok=True)


def read(name):
    return torch.load(a.runs/name/'fixtures.pt', map_location='cpu', weights_only=False)


def summarize(name):
    d = read(name)
    t = d['trace']
    s = json.loads((a.runs/name/'summary.json').read_text())
    settling = 200 if s['force_balance_teacher'] else 75
    lift_fraction = t['qualified'][settling:settling+100, :, 0].float().mean(0)
    # Same predeclared holding/physics checks, plus explicit coverage while
    # the arms rise. Exactly 90 of 100 sampled lift ticks is accepted.
    qualified = d['qualified_left'] & (t['qualified'][settling:settling+100, :, 0].sum(0) >= 90)
    ids = qualified.nonzero().flatten()
    report = dict(scope=s['scope'], candidates=s['candidates'], ik_valid=s['ik_valid'],
                  hold_qualified=s['left_qualified'], lift_and_hold_qualified=len(ids),
                  source_indices=d['source_indices'].tolist(), object_write_attempts=s['object_write_attempts'],
                  rows=[])
    for i in ids.tolist():
        load = t['load_N'][-150:, i, 0]
        report['rows'].append(dict(lane=i, source_index=int(d['source_indices'][i%4]),
            latent=d['latent'][i].tolist() if d.get('latent') is not None else None,
            lift_gain_m=float(d['gain'][i]), lift_four_fraction=float(lift_fraction[i]),
            holding_four_fraction=float(d['retention'][i, 0]), weight_N=float(t['weight'][0, i]),
            mean_load_N=load.mean(0).tolist(), min_average_load_share=float((load.mean(0)/load.mean(0).sum()).min()),
            effective_fingers=float(t['effective_fingers'][-150:, i, 0].mean())))
    return d, ids, report


development, ids, dev_report = summarize('two-axis-sweep')
reserved, reserved_ids, reserved_report = summarize('two-axis-reserved')
assert not set(dev_report['source_indices']) & set(reserved_report['source_indices'])
decoder = torch.load(a.runs/'two-axis-sweep/decoder.pt', map_location='cpu', weights_only=False)
t = development['trace']
command = t['target'][:, :, 0]-decoder['mean']
residual = command-command@decoder['basis']@decoder['basis'].T
plane_error = float(residual.abs().max())
assert plane_error < 1e-6, 'Executed targets left the two-dimensional affine space'

data = {k: v[:, ids].numpy() for k, v in t.items()}
data.update(lane=ids.numpy(), source_index=development['source_indices'][ids%4].numpy(),
            decoder_mean=decoder['mean'].numpy(), decoder_basis=decoder['basis'].numpy(),
            latent=development['latent'][ids].numpy(), initial_states=development['initial_states'][ids].numpy(),
            final_states=development['final_states'][ids].numpy())
np.savez_compressed(export/'left-four-finger-lift-hold.npz', **data)

baseline = json.loads((a.runs/'collect/summary.json').read_text())
result = dict(
    scope='Preliminary hand control experiment; conditional simulated grasp fixtures; no new PPO training or hardware validation',
    original_policy=dict(full_chain_successes=baseline['successes'], candidates=baseline['candidates'],
        left_qualified_lift_samples=baseline['stages']['2']['left']['qualified_samples'],
        left_qualified_hold_samples=baseline['stages']['3']['left']['qualified_samples']),
    development=dev_report, reserved=reserved_report,
    two_dimensional_control=dict(joint_names=decoder['joint_names'], mean_rad=decoder['mean'].tolist(),
        basis=decoder['basis'].tolist(), max_executed_command_plane_residual_rad=plane_error,
        type='Interpretable basis informed by observed index/ring versus middle/little load imbalance; not a fitted universal manifold'),
    dataset=dict(path=str(export/'left-four-finger-lift-hold.npz'), trajectories=len(ids),
        published_path='data/left-four-finger-lift-hold.npz',
        unique_source_poses=len(set(dev_report['rows'][j]['source_index'] for j in range(len(ids)))),
        frames=int(len(t['step'])*len(ids)), dt_s=.02,
        good_lift_samples=int((t['qualified'][75:175, ids, 0] & t['alive'][75:175, ids]).sum()),
        good_final_hold_samples=int((t['qualified'][-150:, ids, 0] & t['alive'][-150:, ids]).sum()),
        warning='Full traces include initialization and settling. Use stage/time/qualified/alive masks; do not train on initialization transients.'),
    qualification=dict(each_finger_min_weight_fraction=.01, max_single_finger_load_share=.55,
        minimum_hand_weight_fraction=.07, minimum_lift_gain_m=.045, minimum_clearance_m=.035,
        lift_required_valid_ticks=90, lift_total_ticks=100, final_hold_required_fraction=.95, final_hold_ticks=150,
        note='All four-finger forces are upward underside normal forces on the box; sidewall friction and thumbs are excluded.'),
    publication_boundary='This tests a left-hand two-axis command space in prepared grasps; entering those grasps from Push/Insert and transfer across poses remain unsolved.')
(a.report/'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
(export/'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
receipt = {str(f.relative_to(a.runs)): hashlib.sha256(f.read_bytes()).hexdigest()
           for f in [a.runs/'collect/trajectories.pt', a.runs/'two-axis-sweep/fixtures.pt',
                     a.runs/'two-axis-reserved/fixtures.pt', export/'left-four-finger-lift-hold.npz']}
(a.report/'data-sha256.json').write_text(json.dumps(receipt, indent=2)+'\n')

if len(ids):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    best = max(dev_report['rows'], key=lambda r: r['effective_fingers'])
    i = best['lane']; time = np.arange(len(t['step']))*.02
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    for j, label in enumerate(['Index', 'Middle', 'Ring', 'Little']):
        axes[0].plot(time, t['load_N'][:, i, 0, j], label=label, linewidth=1.2)
        axes[2].plot(time, t['q'][:, i, 0, j], label=label, linewidth=1.2)
    axes[0].axhline(best['weight_N']*.01, color='gray', linestyle=':', label='1% box weight')
    axes[0].set_ylabel('Upward support (N)'); axes[0].legend(ncol=5, fontsize=8)
    axes[1].plot(time, (t['box_height'][:, i]-t['box_height'][74, i])*1000)
    axes[1].set_ylabel('Box rise (mm)')
    axes[2].set_ylabel('Measured joint angle (rad)'); axes[2].set_xlabel('Simulated time (s)')
    for axis in axes:
        axis.axvspan(1.5, 3.5, color='green', alpha=.10)
        axis.axvspan(5, 8, color='royalblue', alpha=.07)
        axis.grid(alpha=.2)
    fig.suptitle(f'Left four-finger lift/hold: lane {i}, prepared source pose {best["source_index"]}\n'
                 'Two-axis hand commands; native physics; no object assistance after initialization')
    fig.savefig(a.report/'four-finger-example.png', dpi=160)
    plt.close(fig)
    columns = [time, t['stage'][:, i].numpy(), t['alive'][:, i].numpy(), t['qualified'][:, i, 0].numpy(),
               t['box_height'][:, i].numpy(), t['clearance'][:, i].numpy()]
    names = ['time_s', 'stage', 'physical_valid', 'four_finger_valid', 'box_z_m', 'box_clearance_m']
    for key, prefix in [('load_N', 'load_N'), ('q', 'q_rad'), ('target', 'target_rad')]:
        for j, finger in enumerate(['index', 'middle', 'ring', 'little']):
            columns.append(t[key][:, i, 0, j].numpy()); names.append(f'{finger}_{prefix}')
    np.savetxt(export/'best-four-finger-example.csv', np.column_stack(columns), delimiter=',', header=','.join(names), comments='')
for name in ['left-four-finger-lift-hold.npz', 'manifest.json', 'best-four-finger-example.csv']:
    shutil.copy2(export/name, published/name)
print(json.dumps(dict(development=len(ids), reserved=len(reserved_ids), dataset=result['dataset'], plane_error=plane_error), indent=2))
