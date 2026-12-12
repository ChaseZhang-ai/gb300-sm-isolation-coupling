"""Re-evaluate frozen predictions or refit on calibration data in an isolated folder."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--refit", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent
r2 = root / "experiments/round_02/artifacts"
r3 = root / "experiments/round_03"
model = "r3b_c4_roofline_v2_model.json"
sweep = "r3b_nvfp4_perdie_l2_sweep.json"
with tempfile.TemporaryDirectory(dir=root) as scratch:
    out = Path(scratch)
    shutil.copyfile(r3 / "artifacts" / (sweep if args.refit else model), out / (sweep if args.refit else model))
    def run(script):
        subprocess.run([sys.executable, "-B", str(r3 / "src" / script), str(r2), scratch], check=True)
    if args.refit:
        run("fit_c4_roofline_v2.py")
    run("eval_r3b_heldout_v2.py")
    result = json.loads((out / "r3b_heldout_v2_validation.json").read_text())
    score = result["summary_models"]["C4_Roofline_v2"]["wall_runtime_mape_pct"]
    print(f"Evaluated {result['n_heldout_points']} points, wall runtime MAPE = {score:.5f}%")
    if result["n_heldout_points"] != 60 or (not args.refit and round(score, 2) != 2.11):
        raise ValueError("Unexpected validation result")
