"""Run the FRONTIER evaluator (read-only import) on the v0.3.2 shim with the v0.3.2 preprocessing (pad 'zeros').

Output goes to CardioMRIHistory/outputs/eval/<name>, never into the frozen FRONTIER tree.
"""
import sys
from pathlib import Path
FR = Path(r"D:/Science/CardioMRIFRONTIER")
sys.path.insert(0, str(FR)); sys.path.insert(0, str(FR / "scripts"))
import v4_cv
import os
v4_cv.PAD_MODE = os.environ.get("HIST_PAD", "zeros")
from frontier import evaluate
evaluate.OUT = Path(r"D:/Science/CardioMRIHistory/outputs/eval")
evaluate.OUT.mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0]] + sys.argv[1:]
evaluate.main()
