"""Explicit provenance for the audited variable-contact-count reader."""
from pathlib import Path
import hashlib

def provenance(root):
    root = Path(root)
    names = ['ar5/tasks/side_move/stage1_probe/scene.py', 'ar5/tasks/side_move/stage1_probe/env.py', 'ar5/tasks/side_move/joint/runner.py']
    return dict(kind='Variable contact readback width; exact-expression bank provenance compatibility', physics_parameters_changed=False, success_thresholds_changed=False, source_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names})
