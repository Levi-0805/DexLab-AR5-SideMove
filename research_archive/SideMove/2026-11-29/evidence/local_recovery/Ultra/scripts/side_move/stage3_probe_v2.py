"""SideMove Stage3 V2: lift with mandatory bilateral palm force."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ar5.tasks.side_move.stage3_probe_v2.runner import main
if __name__ == '__main__':
    main(3)
