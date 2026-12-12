# Experimental procedures and reproduction

[Project home](README.md) · [Paper](paper/gb300-sm-isolation-coupling-v03.pdf) · [CPU checks](#cpu-checks) · [Hardware protocol](#hardware-protocol) · [Figures and paper](#figures-and-paper)

## CPU checks

Start at the repository root. The [quick start](README.md#reproduction) uses Python 3.11. The pinned packages describe the CPU replay environment, separate from the GPU stack.

1. **Verify** with `python verify.py`. This checks file digests, hashes the canonical JSON containing v2 parameters and constants, then matches that hash against both model and validation records.
2. **Evaluate** with `python replay.py`. The evaluator reads the frozen v2 model, the round 2 v1 model and the measured LLM cases. The replay script places new results in a temporary directory and discards them after printing the metrics.
3. **Refit** with `python replay.py --refit`. The fitter consumes the five round 2 calibration files named in the [model record](experiments/round_03/artifacts/r3b_c4_roofline_v2_model.json) and the [round 3 sweep](experiments/round_03/artifacts/r3b_nvfp4_perdie_l2_sweep.json). Only after fitting does the evaluator load the LLM data. The archived parameter hash starts with `74cd9a8b`. A CPU refit produced `2eec0bfa` and the same 2.10638% MAPE to five decimals. Use the archived model for exact parameter identity.

### Metrics

For a measured slowdown of *s* percent and predicted slowdown of *p* percent, the absolute runtime percentage error is **100 × |p − s| / (100 + s)**. Average over the 60 points. Slowdown MAE uses **|p − s|** in percentage points. Slowdown R² and runtime MAPE answer different questions.

For each precision and M, take the median of five GPU latencies separately for each system. Divide the baseline median by the C4-Aware median. Report the geometric mean across 15 equally weighted ratios. A ratio above one counts as a win. The two-cell pilot and component ablations are excluded.

### Overlap excess

Why does the [benchmark JSON](experiments/round_03/artifacts/r3c_tp4_cudagraph_e2e.json) report 79.30% while the manuscript reports 83.3%? They use different estimates of ideal execution time. For each system and cell, subtract the ideal time from the median of the five seed timings, floor at zero and sum over all 15 cells. The reduction is one minus the C4-Aware sum divided by the naïve CE sum.

| Ideal time per cell | Naïve CE | C4-Aware | Reduction |
|---|---:|---:|---:|
| Benchmark · shared bound | 7.4129 ms | 1.5345 ms | 79.30% |
| Paper · per-engine pipeline bound | 4.6990 ms | 0.7828 ms | 83.34% |

The shared bound takes the larger of isolated compute time and the fastest isolated collective time among CE, NCCL and NVLS. The paper allows each system its own isolated collective time *t* and accounts for the exposed final quarter of the collective. Its bound is **max(compute time, 0.75 × t) + 0.25 × t**. For C4-Aware, read the selected engine from each cell's policy. [verify.py](verify.py) computes both reductions from the archived timings. Neither percentage measures the change in total layer time.

## Hardware protocol

The manuscript reports four 152-SM GB300 GPUs with NV18 connectivity on dual-socket Grace ARM64, driver 595.71.05, CUDA 13.2.78 and the `lmsysorg/sglang:v0.5.10.post1-cu130` image. Reported libraries include PyTorch 2.9.1, NCCL 2.27.7, FlashInfer 0.6.7.post3, CUTLASS 4.4.2 and Triton 3.5.1. GPU scripts also use NVML bindings. The two original experiment specifications describe plans, including candidate images and trays. Use the manuscript and measurements for executed conditions.

Use an idle, dedicated tray. Confirm peer access, multicast support, SM assignments, socket affinity, power limits and clocks before collecting data. Keep isolated and concurrent runs on the same host. Record software versions and the Python hash seed, since some trial shuffles use Python string hashes. Keep all fresh results outside the archived artifact folders. Report binary MiB for working sets and decimal GB/s for bandwidth.

### Round 1 · Pilot and mapping

[Plan](experiments/round_01/experiment_spec.json) · [Source](experiments/round_01/src/) · [Summary](experiments/round_01/artifacts/pilot_summary_metrics.json)

1. Run the topology probe to obtain the pairwise SM latency matrix. Group SMs by coherence latency and check assignments against the Green Context records.
2. Compare isolated HBM and L2 kernels with concurrent peer traffic, then repeat with GEMMs. Keep send, receive and bidirectional conditions separate. Inspect the recorded SASS verification before interpreting kernel paths.
3. Sweep Green Context partitions and measure sustained clock and power behavior. Keep these pilot rows separate from the formal telemetry count.

### Round 2 · Controlled comparisons

[Plan](experiments/round_02/experiment_spec.json) · [Source](experiments/round_02/src/) · [Summary](experiments/round_02/artifacts/formal_summary_metrics.json)

1. Establish the preflight bandwidth and capacity references. Run directional copies at matched rates, sweep working set size, then vary burst structure and peer count. Compare the synthetic controls with GEMMs and multicast.
2. Sample NVML at nominal 10 ms intervals during sustained runs. Compare elapsed time and cycle-normalized slowdown. Vary CPU load and retain the other socket as a control.
3. Change SM count and die balance separately. Rotate buffers for cold-cache comparisons to distinguish cache reuse from partition effects.
4. Fit v1 and evaluate the LLM shapes. Keep the eager layer tests separate from the graph-captured round 3 measurements. The round 2 code assumes a Linux container layout with binaries in `/work/bin` and cached libraries in `/work/cache`.

### Round 3 · Controls, model and layer tests

[Source](experiments/round_03/src/) · [Summary](experiments/round_03/artifacts/round03_summary_metrics.json) · [Pilot](experiments/round_03/artifacts/r3c_pilot_check.json)

- **A** removes per-iteration synchronization across sockets. Compare CPU load on and off at both idle and full copy traffic. Round 2 contributes 299,856 telemetry rows and round 3 adds 51,516, giving 351,372 excluding headers. The pilot has another 78,352.
- **B** fixes K at 8192 and varies N from 4096 to 24576 to move the matrix footprint through the per-die cache boundary. Use the CPU procedure above to fit and evaluate v2.
- **C** captures six strategies on four GPUs. Start with BF16 M = 64 and 4096. Check graph capture, monotonic compute scaling and output cosine similarity of at least 0.996. This tolerance allows numerical differences. Then run BF16, FP8 and NVFP4 at M = 16, 64, 256, 1024 and 4096 in randomized blocks.

The following Linux example shows the round 3 layer entry point using the archived model. It requires the GPU environment above. The original cluster launcher was unavailable and these GPU commands were not run during packaging.

```bash
set -eu
src=experiments/round_03/src
model=experiments/round_03/artifacts/r3b_c4_roofline_v2_model.json
test -s "$model"
out=$(mktemp -d "$PWD/run.XXXXXX")
nvcc -O3 -std=c++17 -arch=sm_103a -shared -Xcompiler=-fPIC \
  "$src/libce_nvls_driver_r3.cu" -lcuda -o "$out/driver.so"
export PYTHONHASHSEED=0
python "$src/r3c_tp4_cudagraph_e2e.py" --pilot --out-dir "$out" \
  --lib-path "$out/driver.so" --model-path "$model"
```

Inspect the pilot JSON and confirm NVLS is available. Repeat the Python command without `--pilot` for the full grid. The A and B measurement scripts take the output directory and driver library as positional arguments. Record any changes to affinity or runtime settings.

## Figures and paper

The six vector originals are in [paper/figures](paper/figures/). The README previews were rendered from those PDFs. The plotting script resolves data relative to this repository. Set `FIGURE_DIR` to keep new output separate.

```bash
FIGURE_DIR=build/figures python paper/generate_figures.py
mkdir -p build/manuscript
cp -R paper/. build/manuscript/
cd build/manuscript
name=gb300-sm-isolation-coupling-v03
pdflatex -halt-on-error "$name"
bibtex "$name"
pdflatex -halt-on-error "$name"
pdflatex -halt-on-error "$name"
```

This builds the 12-page paper using the original plots. To test regenerated figures, replace the PDFs in the build copy first. The tested TeX Live 2026 installation included Times metrics (ptmr8t), natbib, multirow, booktabs and enumitem.

## Provenance

The paper and plot PDFs are the original v03 files. Each round pairs archived measurements with the matching experiment source. The public-facing file layout shortens host labels and removes machine-specific workspace prefixes. Operational logs, workflow reviews, credentials and unrelated research are excluded. Checksums cover the distributed copies. No new hardware measurements were collected for this archive.
