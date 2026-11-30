"""Remove importer references to empty flange visuals; geometry is unchanged."""
import sys
import os
from pathlib import Path
from isaaclab.app import AppLauncher
launcher=AppLauncher(headless=True)
from pxr import Sdf, Usd
root=Path(__file__).resolve().parents[1]/'assets/AR5/usd'
layer=Sdf.Layer.FindOrOpen(str(root/'configuration/ar5_b06_full_base.usd'))
removed=[]
for side in ['L','R']:
    path=f'/{layer.defaultPrim}/{side}_ar5_flange/visuals'
    spec=layer.GetPrimAtPath(path)
    if spec:
        spec.referenceList.ClearEdits();spec.active=False;removed.append(path)
layer.Save()
stage=Usd.Stage.Open(str(root/'ar5_b06_full.usd'))
layers=[l.realPath for l in stage.GetUsedLayers() if l.realPath]
assert all(root.resolve() in Path(p).resolve().parents for p in layers),layers
print('USD_PREPARED',removed,'layers',layers,flush=True)
sys.stdout.flush();os._exit(0)
