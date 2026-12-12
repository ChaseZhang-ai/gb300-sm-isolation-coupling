"""Verify the release and independently recover the README results on CPU."""
from pathlib import Path
import hashlib
import json
from statistics import geometric_mean, median, mean

root = Path(__file__).resolve().parent
data = root / "experiments/round_03/artifacts"

def load(name):
    return json.loads((data / name).read_text(encoding="utf-8"))

def check(ok, message):
    if not ok:
        raise ValueError(message)

manifest = root / "SHA256SUMS"
for line in manifest.read_text().splitlines():
    expected, path = line.split("  ", 1)
    check(hashlib.sha256((root / path).read_bytes()).hexdigest() == expected, path)

model = load("r3b_c4_roofline_v2_model.json")
validation = load("r3b_heldout_v2_validation.json")
payload = {k: model[k] for k in ("params", "constants")}
digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
check(digest == model["params_sha256"] == validation["frozen_v2_sha256"], "Model mismatch")
points = validation["points_60"]
check(len(points) == 60, "Validation count")
for key, target in [("ah1", 10.09), ("c4v2", 2.11)]:
    errors = [100 * abs(p[f"pred_{key}_wall_pct"] - p["obs_wall_pct_med"]) /
              (100 + p["obs_wall_pct_med"]) for p in points]
    print(f"{key:12} wall runtime MAPE {mean(errors):.4f}%")
    check(round(mean(errors), 2) == target, key)

cells = load("r3c_tp4_cudagraph_e2e.json")["cells"]
check(len(cells) == 15, "Cell count")
for baseline, expected in [("Sequential", 1.167), ("Unpartitioned-NCCL", 1.012),
                           ("Naive-ZeroSM-CE", 1.350), ("Static-GreenContext", 1.141),
                           ("NVLS-Overlap", 1.003)]:
    ratios = []
    for cell in cells.values():
        runs = cell["per_seed_ms"]
        check(len(runs[baseline]) == len(runs["C4-Aware"]) == 5, "Seed count")
        ratios.append(median(runs[baseline]) / median(runs["C4-Aware"]))
    speed = geometric_mean(ratios)
    print(f"{baseline:22} {speed:.5f}x   {sum(r > 1 for r in ratios)}/15 wins")
    check(round(speed, 3) == expected, baseline)
