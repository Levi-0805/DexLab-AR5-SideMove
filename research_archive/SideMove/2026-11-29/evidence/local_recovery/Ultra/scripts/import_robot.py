"""Reproduce runtime assets from the exact user-provided archive."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('archive',type=Path);args=parser.parse_args()
with zipfile.ZipFile(args.archive) as archive:
    prefix=archive.namelist()[0].split('/')[0]+'/'
    for info in archive.infolist():
        relative=Path(info.filename.removeprefix(prefix))
        if info.is_dir() or not relative.parts or '..' in relative.parts or relative.is_absolute(): continue
        destination=ROOT/'assets/ar5'/relative
        destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(archive.read(info))
    for suffix,target in [('models/joint_config.json','joint_config.json'),('hand/LICENSE','B06-LICENSE')]:
        (ROOT/'assets/AR5'/target).write_bytes(archive.read(prefix+suffix))
    for info in archive.infolist():
        relative=info.filename.removeprefix(prefix)
        if relative.startswith('usd/') and not info.is_dir() and relative.endswith('.usd'):
            destination=ROOT/'assets/AR5'/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(archive.read(info))
record=dict(archive_name=args.archive.name,sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
            preparation='scripts/prepare_usd.py removes two unresolved references to empty flange visuals; physical geometry unchanged',
            arm='AR5-5_08L/R-W4C4A6-ZY2',hand='ZWHAND-B06, 0.430kg per hand, 6 active + 10 mimic per side',
            mimic='Rigid linear approximation from supplied asset; no independent follower motor')
(ROOT/'assets/AR5/provenance.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
