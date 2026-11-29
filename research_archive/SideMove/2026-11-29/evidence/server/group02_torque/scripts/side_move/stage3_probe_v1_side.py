"""SideMove Stage3: reproduce V1, accepting palm or thumb side support."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ar5.tasks.side_move.stage3_probe_v1_side.runner import main
if __name__=='__main__':
    main(3)
