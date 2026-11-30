"""SideMove Stage3 Lift Probe."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ar5.tasks.side_move.lift_probe.runner import main
if __name__=='__main__':main(3)
