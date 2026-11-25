"""Select a model before importing the environment; legacy remains reproducible."""
import json
import os
from ar5 import ROOT

NAME = os.environ.get('AR5_ROBOT_PROFILE', 'legacy')
if NAME not in ('legacy', 'dexgym-lab'):
    raise ValueError(f'Unknown robot profile: {NAME}')
LAB = NAME == 'dexgym-lab'
if LAB:
    from ar5.lab_model import contract, USD
    JOINTS = contract()
else:
    JOINTS = json.loads((ROOT/'assets/AR5/joint_config.json').read_text())
    USD = ROOT/'assets/AR5/usd/ar5_b06_full.usd'
ACTIVE = [j['name'] for j in JOINTS['active_joints']]


def lab_ready(stage=0):
    return json.loads((ROOT/'configs/SideMoveLabReady.json').read_text())['ready'][stage]


def palm_name(side):
    return f'{side}_hand_base_link' if LAB else f'{side}_B06_base_link'
