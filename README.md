![Beyond SM Isolation — compute and communication on four NVIDIA GB300 GPUs](visuals/cover.svg)

**[Read the paper · v03 PDF](paper/gb300-sm-isolation-coupling-v03.pdf)**　/　[Experimental procedures](METHODS.md)　/　[Browse the data](experiments/)　/　[LaTeX source](paper/gb300-sm-isolation-coupling-v03.tex)

Can a matrix multiplication run undisturbed when communication uses none of its streaming multiprocessors (SMs)? On four GB300 GPUs, even a copy engine can slow down computation. In a cold-cache NVFP4 test, receiving data slowed the kernel by **13.64%**, compared with **3.04%** when sending at the same bandwidth.

## Contents

[Results](#results) · [Memory traffic](#memory-traffic) · [Cache capacity](#cache-capacity) · [Die placement](#die-placement) · [Module power](#module-power) · [Prediction](#prediction) · [Layer benchmarks](#layer-benchmarks) · [Reproduction](#reproduction) · [Artifact map](#artifact-map) · [Citation](#citation)

## Results

| Question | Comparison | Measured result |
|---|---|---|
| How much does traffic direction matter? | Receive vs. transmit at 721 GB/s, NVFP4 M = 256 | 10.61 percentage points more slowdown¹ |
| Can we predict runtime? | Linear HBM model → C4-Roofline v2, 60 held-out points | 10.09% → **2.11%** mean absolute percentage error |
| Does dispatch help against overlapping NCCL? | C4-Aware vs. unpartitioned NCCL | **1.012×** geometric mean, 13 of 15 wins |
| How much does the baseline matter? | Same policy vs. sequential execution | **1.167×** geometric mean, 15 of 15 wins |

¹ The [paired differences](experiments/round_02/artifacts/formal_summary_metrics.json) have a median of 10.6112 points. Subtracting the two displayed medians gives a slightly different number. The layer timings measure a tensor-parallel workload with synthetic inputs. They do not measure full-model serving throughput.

## Memory traffic

![Directional copy-engine stalls, synthetic access patterns and communication engines](visuals/fig1_directional_ce_and_synthetic.png)

At matched bandwidth, receive traffic writes to local memory while transmit traffic reads it. The synthetic read bursts in the middle panel help separate the effect of the access pattern from the GEMM implementation. [Measurements](experiments/round_02/artifacts/p1_directional_ce_and_l2_cliff.json) · [Figure 1 PDF](paper/figures/fig1_directional_ce_and_synthetic.pdf)

## Cache capacity

![Effective bandwidth and slowdown around the L2 capacity boundary](visuals/fig2_l2_capacity_cliff.png)

A 120 MiB working set fits below the isolated cache knee. Incoming writes move the knee down by about 15 MiB, putting the same workload on the steep part of the curve. The inset shows why reserving cache can also hurt at 192 MiB. [Pinning experiment](experiments/round_02/artifacts/p5_tp4_layer_mitigations.json) · [Figure 2 PDF](paper/figures/fig2_l2_capacity_cliff.pdf)

## Die placement

![Interleaved SM map, cold-cache scaling and balanced versus skewed placement](visuals/fig3_dual_die_and_green_ctx.png)

The latency probe groups 152 SMs into two interleaved sets of 76. With 48 SMs assigned to compute, concentrating them on one die reduces throughput by 7.55% under concurrent copy traffic compared with a balanced split. [Latency matrix](experiments/round_01/artifacts/probe0_smid_latency_matrix.csv) · [Figure 3 PDF](paper/figures/fig3_dual_die_and_green_ctx.pdf)

## Module power

![Cycle and wall-time changes, link power and socket-local CPU load](visuals/fig4_dvfs_and_module2900w.png)

Clock changes can hide stalls in wall time. In the barrier-free control, loading the CPUs on one socket reduced the paired GPUs' power by roughly 126–131 W. The other socket provides a simultaneous control. [Barrier-free trials](experiments/round_03/artifacts/r3a_barrier_free_module2900w.json) · [Figure 4 PDF](paper/figures/fig4_dvfs_and_module2900w.pdf)

## Prediction

![Per-die capacity sweep, prediction errors and observed versus predicted slowdowns](visuals/fig5_c4_roofline_heldout.png)

C4-Roofline v2 combines a directional bandwidth model with a per-die cache term. The fit uses 141 calibration points. The evaluation reuses the 60 LLM points from the earlier v1 evaluation. They were excluded from fitting, but no new independent test set was collected after model revision. Despite low aggregate runtime error, NVFP4 alone has poor slowdown prediction (R² = −1.65). [Parameters](experiments/round_03/artifacts/r3b_c4_roofline_v2_model.json) · [Predictions](experiments/round_03/artifacts/r3b_heldout_v2_validation.json) · [Figure 5 PDF](paper/figures/fig5_c4_roofline_heldout.pdf)

## Layer benchmarks

![CUDA Graph layer speedups by precision and batch size, with baseline comparisons and ablations](visuals/fig6_tp4_end_to_end.png)

The heatmap shows speedup over naïve copy engines, with overlapping NCCL in parentheses. The policy selects NVLS through M = 1024 and NCCL at M = 4096 in the measured grid.

| Baseline | C4-Aware speedup | Faster cells |
|---|---:|---:|
| Naïve zero-SM copy engine | 1.350× | 15/15 |
| Sequential | 1.167× | 15/15 |
| Static Green Context | 1.141× | 15/15 |
| Unpartitioned NCCL | 1.012× | 13/15 |
| NVLS overlap | 1.003× | 8/15 |

The small margin over NVLS makes it an important comparison. Wins count lower median latency across five seeds and do not establish statistical significance. [Per-seed timings](experiments/round_03/artifacts/r3c_tp4_cudagraph_e2e.json) · [Figure 6 PDF](paper/figures/fig6_tp4_end_to_end.pdf)

The paper reports an **83.3% reduction in excess latency** relative to naïve CE. The benchmark summary gives 79.3% with a shared baseline. [Compare both calculations](METHODS.md#overlap-excess) using the same seed timings.

## Reproduction

Run the integrity and result checks from the repository root with Python 3.11 or newer. No GPU or external packages are needed for this step.

```bash
python verify.py
```

For frozen-model evaluation, a fresh refit and figure regeneration, use a clean Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
python replay.py
python replay.py --refit
FIGURE_DIR=build/figures python paper/generate_figures.py
```

Both replay modes returned **60 points and 2.10638% wall runtime MAPE** on the tested stack. See [Methods and reproduction](METHODS.md) for the hardware protocol, formulas and manuscript build.

## Artifact map

| Location | Contents |
|---|---|
| [Paper](paper/) | Original PDF, LaTeX, bibliography, vector plots and plotting script |
| [Round 1](experiments/round_01/) | Pilot measurements, topology probe and SM assignments |
| [Round 2](experiments/round_02/) | Controlled sweeps, code verification, power traces, v1 calibration and LLM measurements |
| [Round 3](experiments/round_03/) | Barrier-free control, per-die sweep, v2 fit, validation and CUDA Graph layer timings |
| [Checksums](SHA256SUMS) | SHA-256 digests for the research files and reproduction scripts |

## Citation

The manuscript credits the study collectively. This entry identifies the archived version without assigning a publication venue.

```bibtex
@misc{beyondsmisolation2026,
  author = {{RSI-Science Computer Architecture Characterization Study}},
  title = {Beyond {SM} Isolation: Dissecting Non-{SM} Compute--Communication
           Interference Across Memory, {L2} Cache, Dual-Die Topology,
           and Module Power on 4$\times$ {NVIDIA GB300}},
  year = {2026},
  note = {Manuscript and research artifacts, version 03},
  url = {https://github.com/ChaseZhang-ai/gb300-sm-isolation-coupling}
}
```

[Back to contents ↑](#contents)
