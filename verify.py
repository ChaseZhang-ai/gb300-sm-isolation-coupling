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

# The benchmark and manuscript subtract different ideal pipeline times.
for shared, target in ((True, 79.30), (False, 83.34)):
    totals = []
    for system in ("Naive-ZeroSM-CE", "C4-Aware"):
        excess = 0.0
        for cell in cells.values():
            engine = "ce" if system == "Naive-ZeroSM-CE" else cell["c4_policy"]["engine"]
            comm = cell[f"t_{engine}_iso_ms"]
            ideal = max(cell["t_comp_iso_ms"], 0.75 * comm) + 0.25 * comm
            if shared:
                ideal = cell["t_ideal_zero_contention_ms"]
            excess += max(0.0, median(cell["per_seed_ms"][system]) - ideal)
        totals.append(excess)
    reduction = 100 * (1 - totals[1] / totals[0])
    label = "Shared" if shared else "Per-engine"
    print(f"{label} bound: {totals[0]:.4f} -> {totals[1]:.4f} ms ({reduction:.2f}% reduction)")
    check(round(reduction, 2) == target, label)
