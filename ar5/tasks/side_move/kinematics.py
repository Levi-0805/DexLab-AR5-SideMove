"""SideMove arm kinematics shared by native control and differentiable rewards."""
import json
from types import SimpleNamespace

from ar5 import ROOT
from ar5.reference.kinematics import TensorArm


def arm(tag, device):
    spec = json.loads((ROOT/'configs/SidePivotKinematics.json').read_text())
    names = [f'{tag}_joint{i}' for i in range(1,8)]
    chain, lower, upper = [], [], []
    for j in spec['arms'][tag]:
        index = names.index(j['name']) if j['name'] in names else None
        chain.append((j['T'],index,j['axis'] if index is not None else None,j['name']))
        if index is not None:
            lower.append(j['limits'][0]); upper.append(j['limits'][1])
    return TensorArm(SimpleNamespace(chain=chain,lo=lower,hi=upper),device)
