"""Strict input contract for measured Stage2-to-Stage3 handoffs."""
import hashlib
import json
from pathlib import Path
import torch

STATE_KEYS = ('q', 'qd', 'target', 'box', 'table', 'dr')


def validate_payload(payload, minimum=8192):
    if payload.get('recipe') != 's3-v3' or payload.get('stage') != 3 or not payload.get('validated'):
        raise ValueError('Expected a certified s3-v3 Stage2-terminal bank')
    states = payload['states']
    n = len(states['q'])
    if n < minimum or any(len(states[k]) != n for k in STATE_KEYS):
        raise ValueError('Insufficient or inconsistent exact endpoint states')
    dimensions = dict(q=len(payload['joint_names']), qd=len(payload['joint_names']), target=26, box=13, table=7, dr=6)
    if any(states[k].shape != (n, width) for k, width in dimensions.items()):
        raise ValueError('Endpoint state dimensions differ from the robot contract')
    p = payload['provenance']
    if p.get('origin') != 'unmodified successful Stage2 policy terminals' or p.get('state_transformations') != []:
        raise ValueError('Relocated or synthetically regrasped states cannot initialize this task')
    if p.get('stage2_recipe') != 's2-v2' or not p.get('all_complete_stage2_terminal_gates'):
        raise ValueError('The accepted Stage2 producer and full terminal certificate are required')
    proof = payload['stage2_proof']
    if len(proof['terminal_gate']) != n or not proof['terminal_gate'].all() or not proof['opened'].all():
        raise ValueError('Every endpoint needs its complete Stage2 success/history certificate')
    if not (proof['dwell'] >= 15).all():
        raise ValueError('Stage2 terminal dwell was not satisfied')
    if not all(torch.isfinite(states[k]).all() for k in STATE_KEYS):
        raise ValueError('Nonfinite endpoint data')
    return payload


def load_bank(path, minimum=8192):
    path = Path(path)
    receipt = json.loads((path.parent/'bank.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['bank_sha256']:
        raise ValueError('Endpoint bank bytes differ from the collection receipt')
    return validate_payload(torch.load(path, map_location='cpu', weights_only=False), minimum)
