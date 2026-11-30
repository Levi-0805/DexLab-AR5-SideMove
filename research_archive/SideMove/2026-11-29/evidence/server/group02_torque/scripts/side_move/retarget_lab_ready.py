"""Find new-model joint seeds for the original task's palm poses; no dynamics claims."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ar5.lab_model import arm
from ar5.reference.kinematics import TensorArm


def legacy_arm(side, device='cpu'):
    data = json.loads((ROOT/'configs/SidePivotKinematics.json').read_text())['arms'][side]
    names = [f'{side}_joint{i}' for i in range(1, 8)]
    ch, lo, hi = [], [], []
    for j in data:
        ix = names.index(j['name']) if j['name'] in names else None
        ch.append((j['T'], ix, j['axis'] if ix is not None else None, j['name']))
        if ix is not None:
            lo.append(j['limits'][0]); hi.append(j['limits'][1])
    return TensorArm(SimpleNamespace(chain=ch, lo=lo, hi=hi), device)


def solve_pose(kin, T, seeds, iterations=160):
    q, error = kin.solve(seeds, T[:, :3, 3], T[:, :3, :3], iterations=iterations,
                         rotation_weight=torch.full((len(seeds),), .4, device=seeds.device))
    actual, _ = kin.fk_jac(q)
    # Matrix norm remains well conditioned close to zero orientation error.
    orientation = (actual[:, :3, :3] - T[:, :3, :3]).square().sum((1, 2)).sqrt()
    return q, error, orientation


def main():
    torch.set_num_threads(4); torch.manual_seed(20261125)
    first = [2.66745090,-.70462883,-1.42793381,1.57441175,-.69786531,.09183970,-.35835242,
             .052,.0222,.30,.30,.30,.30,-.04877327,1.12055910,-.80713570,1.89792085,
             1.24734724,-.80488950,-.04470383,.052,.0222,.55,.55,.55,.55]
    readies = [first] + [json.loads((ROOT/f'configs/SideMoveStage{k}Seeds.json').read_text())['fixtures'][0]['target']
                         for k in (2, 3, 4)]
    # PPO Ultra's side-support holding prior differs from the older strict-palm
    # stage-4 probe fixture. Retarget its recorded terminal medoid instead.
    payload=torch.load(ROOT/'assets/reset_banks/SideMoveJointSideHold-v2.pt',map_location='cpu',weights_only=False)
    readies[3]=payload['holding_ready']
    results, receipts = [], []
    for stage, ready in enumerate(readies):
        new = list(ready)
        for i, side in enumerate('LR'):
            old, kin = legacy_arm(side), arm(side)
            q = torch.tensor(ready[i*13:i*13+7])[None]
            if stage == 1:
                T, _ = old.fk_jac(q)
                q = old.solve(q, T[:, :3, 3] + q.new_tensor([0., -.020, 0.]), T[:, :3, :3], iterations=16)[0]
            T, _ = old.fk_jac(q)
            seeds = kin.lower + (kin.upper-kin.lower)*torch.rand(512, 7)
            seeds[0] = q[0]
            solved, err, rot = solve_pose(kin, T.expand(512, -1, -1), seeds)
            margin = torch.minimum(solved-kin.lower, kin.upper-solved).amin(-1)
            valid = (err < 1e-4) & (rot < .002) & (margin > .02)
            if not valid.any():
                raise RuntimeError(f'No feasible palm pose for stage {stage+1} side {side}')
            score = margin - .01*(solved-q).square().sum(-1)
            best = torch.where(valid, score, -torch.inf).argmax()
            new[i*13:i*13+7] = solved[best].tolist()
            receipts.append(dict(stage=stage+1, side=side, position_error_m=float(err[best]),
                                 rotation_matrix_error=float(rot[best]), joint_margin_rad=float(margin[best])))
        results.append(new)
    output = dict(ready=results, checks=receipts, qualification='kinematics only; native contact validation required')
    (ROOT/'configs/SideMoveLabReady.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(receipts, indent=2))


if __name__ == '__main__':
    main()
