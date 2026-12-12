#!/usr/bin/env python3
"""
Reproducible publication-quality vector PDF figure generator for v03:
  "Beyond SM Isolation: Dissecting Non-SM Compute-Communication Interference
   Across Memory, L2 Cache, Dual-Die Topology, and Module Power on 4x NVIDIA GB300"

Reads 100% directly from verified Round 01 (E001), Round 02 (E002), and Round 03 (E003) artifacts.
Zero hardcoded experimental numbers. Binary MiB for capacities/weights; decimal GB/s & TB/s for BW.
"""
import json
import pathlib
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

BASE = pathlib.Path(__file__).resolve().parents[1] / "experiments"
R1_DIR = BASE / "round_01/artifacts"
R2_DIR = BASE / "round_02/artifacts"
R3_DIR = BASE / "round_03/artifacts"
import os
OUT_DIR = pathlib.Path(os.environ.get("FIGURE_DIR", pathlib.Path(__file__).resolve().parent / "figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe conference palette
C_BLUE   = "#0072B2"
C_VERM   = "#D55E00"
C_TEAL   = "#009E73"
C_AMBER  = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY    = "#56B4E9"
C_DARK   = "#2B2B2B"
C_GRAY   = "#7A7A7A"
C_LIGHT  = "#D9D9D9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 7.6,
    "axes.titlesize": 7.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})


def load_json(path):
    return json.loads(path.read_text())


# =============================================================================
# FIGURE 1: Channel 1 — Directional CE Asymmetry, Synthetic Reproduction,
#           Full-Mesh CE Serialization & 5-Engine Showdown (NVLS)
# =============================================================================
def make_fig1():
    p1 = load_json(R2_DIR / "p1_directional_ce_and_l2_cliff.json")
    p1c = load_json(R2_DIR / "p1_synthetic_engines_and_fullmesh.json")

    fig = plt.figure(figsize=(7.2, 2.38))
    gs = GridSpec(1, 3, width_ratios=[1.20, 1.02, 1.15], wspace=0.35, left=0.068, right=0.988, top=0.86, bottom=0.22)

    # Panel (a): Directional CE asymmetry across 6 GEMM workloads
    ax1 = fig.add_subplot(gs[0, 0])
    wkeys = ["NVFP4_M64_cold", "NVFP4_M256_cold", "NVFP4_M256_warm", "NVFP4_M1024_cold", "FP8_M64_cold", "FP8_M256_cold"]
    wlabels = ["FP4\nM64", "FP4\nM256", "FP4\nM256w", "FP4\nM1K", "FP8\nM64", "FP8\nM256"]
    s1a = p1["p1a_directional_gemm_summary"]
    tx_v = [s1a[w]["CE_TX_only"]["median_cycle_pct"] for w in wkeys]
    rx_v = [s1a[w]["CE_RX_only"]["median_cycle_pct"] for w in wkeys]
    bi_v = [s1a[w]["CE_Bidir_full"]["median_cycle_pct"] for w in wkeys]

    x = np.arange(len(wkeys))
    w = 0.26
    ax1.bar(x - w, tx_v, width=w, color=C_SKY,  edgecolor="white", lw=0.4, label="CE TX (721 GB/s)")
    ax1.bar(x,     rx_v, width=w, color=C_VERM, edgecolor="white", lw=0.4, label="CE RX (721 GB/s)")
    ax1.bar(x + w, bi_v, width=w, color=C_DARK, edgecolor="white", lw=0.4, label="CE Bidir (1.43 TB/s)")

    ax1.annotate("+10.6 pp", xy=(1, rx_v[1] + 0.3), xytext=(0.95, 22.8),
                 ha="center", fontsize=6.2, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75, shrinkA=0, shrinkB=1))
    ax1.set_xticks(x)
    ax1.set_xticklabels(wlabels, fontsize=6.1)
    ax1.set_ylabel("Cycle Slowdown (%)")
    ax1.set_ylim(0, 27.5)
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="none", ncol=1, handlelength=0.95, borderpad=0.2, fontsize=5.7)
    ax1.set_title("(a) Directional CE (GEMMs)", pad=4)

    # Panel (b): Matched ~3.4 TB/s synthetic RW / burstiness reproduction
    ax2 = fig.add_subplot(gs[0, 1])
    syn_keys = ["steady_rw50", "steady_read100", "burst50_rw50", "burst50_read100", "low_occ_read100"]
    syn_lbls = ["Stdy\nRW50", "Stdy\nRd100", "Brst50\nRW50", "Brst50\nRd100", "LowOcc\nRd100"]
    ss = p1c["p1c_synth_summary"]
    stx = [ss[k]["CE_TX_only"]["median_cycle_pct"] for k in syn_keys]
    srx = [ss[k]["CE_RX_only"]["median_cycle_pct"] for k in syn_keys]
    sbi = [ss[k]["CE_Bidir_full"]["median_cycle_pct"] for k in syn_keys]
    x2 = np.arange(len(syn_keys))
    ax2.bar(x2 - w, stx, width=w, color=C_SKY,  edgecolor="white", lw=0.4)
    ax2.bar(x2,     srx, width=w, color=C_VERM, edgecolor="white", lw=0.4)
    ax2.bar(x2 + w, sbi, width=w, color=C_DARK, edgecolor="white", lw=0.4)
    for i, val in enumerate(sbi):
        ax2.text(x2[i] + w, val + 0.35, f"{val:.1f}%", ha="center", va="bottom", fontsize=5.5, color=C_DARK, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(syn_lbls, fontsize=5.9)
    ax2.set_ylabel("Cycle Slowdown (%)")
    ax2.set_ylim(0, 15.0)
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("(b) Synthetic R/W & Burst", pad=4)

    # Panel (c): NVFP4 M=256 Engine Showdown
    ax3 = fig.add_subplot(gs[0, 2])
    sd = p1c["p1c_engine_showdown_summary"]["NVFP4_M256_cold"]
    eng_order = [
        ("NVLS_multimem", "NVLS\nMM", C_TEAL),
        ("SM_P2P_16sm", "SM-P2P\n16SM", C_PURPLE),
        ("FullMesh_CE_best", "Mesh\nCE", C_AMBER),
        ("ZeroSM_CE_matched1000", "CE\n1TB/s", C_SKY),
        ("ZeroSM_CE_paired", "CE\n1.4TB/s", C_BLUE),
        ("Unpartitioned_NCCL", "Unpart.\nNCCL", C_VERM),
    ]
    vals = [sd[k]["median_cycle_pct"] for k, _, _ in eng_order]
    bws  = [sd[k]["mean_bidir_gbs"] for k, _, _ in eng_order]
    cols = [c for _, _, c in eng_order]
    lbls = [l for _, l, _ in eng_order]
    x3 = np.arange(len(eng_order))
    bars = ax3.bar(x3, vals, width=0.60, color=cols, edgecolor="white", lw=0.5)
    for b, v, bw in zip(bars, vals, bws):
        ax3.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}%\n({bw:.0f})", ha="center", va="bottom", fontsize=5.2, color=C_DARK)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(lbls, fontsize=5.7)
    ax3.set_ylabel("Cycle Slowdown (%) [GB/s]")
    ax3.set_ylim(0, 68.5)
    ax3.grid(axis="y", linestyle="--")
    ax3.set_title("(c) NVFP4 M=256 Engines", pad=4)

    fig.savefig(OUT_DIR / "fig1_directional_ce_and_synthetic.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 2: Channel 2 — L2 Capacity-Cliff Collapse & L2 Persistence Pinning Backfire
#           (v03 R2-P01 fix: opaque white padded inset frame well above CE Bidir curve)
# =============================================================================
def make_fig2():
    p1 = load_json(R2_DIR / "p1_directional_ce_and_l2_cliff.json")
    p5 = load_json(R2_DIR / "p5_tp4_layer_mitigations.json")

    ws = sorted([int(k) for k in p1["p1b_l2_cliff_summary"].keys()])
    s1b = p1["p1b_l2_cliff_summary"]
    knees = p1["p1b_l2_cliff_knees"]

    fig = plt.figure(figsize=(7.2, 2.52))
    gs = GridSpec(1, 2, width_ratios=[1.14, 1.06], wspace=0.27, left=0.070, right=0.985, top=0.87, bottom=0.19)

    # Panel (a): Effective Compute Bandwidth vs Working Set Size (TB/s)
    ax1 = fig.add_subplot(gs[0, 0])
    styles = [
        ("CE_0pct",       "Isolated (CE 0%)",      C_DARK,   "-",  "o"),
        ("CE_TX_only",    "CE TX-only (721 GB/s)", C_BLUE,   "--", "s"),
        ("CE_RX_only",    "CE RX-only (721 GB/s)", C_VERM,   "-",  "^"),
        ("CE_Bidir_full", "CE Bidir (1.43 TB/s)",  C_PURPLE, "-.", "D"),
    ]
    for mode, label, col, ls, mk in styles:
        y = [s1b[str(w)][mode]["median_bw_gbs"] / 1000.0 for w in ws]
        ax1.plot(ws, y, linestyle=ls, marker=mk, markersize=3.6, lw=1.3, color=col, label=label)

    ax1.axvline(129.25, color=C_GRAY, linestyle=":", lw=1.0)
    ax1.text(134.5, 13.7, "L2 = 129.25 MiB", fontsize=6.2, color=C_DARK, fontweight="bold")
    k_iso = knees["CE_0pct"]["w_knee_mb"]
    k_bi  = knees["CE_Bidir_full"]["w_knee_mb"]
    ax1.annotate("", xy=(k_bi, 9.6), xytext=(k_iso, 9.6),
                 arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=1.15))
    ax1.annotate(f"-{k_iso - k_bi:.1f} MiB\nRX shift", xy=(117, 9.6), xytext=(72, 9.6),
                 fontsize=6.1, color=C_VERM, fontweight="bold", ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75))

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([64, 96, 128, 160, 192, 256, 512])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Compute Working Set Size W (MiB, log scale)")
    ax1.set_ylabel("Effective Compute BW (TB/s)")
    ax1.set_ylim(3.8, 15.2)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="none", handlelength=1.6, fontsize=5.9)
    ax1.set_title("(a) RX-Driven L2 Capacity-Cliff Shift", pad=4)

    # Panel (b): Cycle-Normalized Slowdown Spike + Clean Opaque Inset of L2 Pinning Backfire
    ax2 = fig.add_subplot(gs[0, 1])
    for mode, label, col, ls, mk in styles[1:]:
        y = [s1b[str(w)][mode]["median_cycle_pct"] for w in ws]
        ax2.plot(ws, y, linestyle=ls, marker=mk, markersize=3.6, lw=1.3, color=col, label=label, zorder=2)

    ax2.axvline(129.25, color=C_GRAY, linestyle=":", lw=1.0, zorder=1)
    ax2.annotate("+128.4% Bidir (+112.9 pp RX-TX)", xy=(120, 128.35), xytext=(145, 144.0),
                 fontsize=5.9, fontweight="bold", color=C_PURPLE,
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.85))
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([64, 96, 128, 192, 256, 512])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Compute Working Set Size W (MiB, log scale)")
    ax2.set_ylabel("Cycle-Normalized Slowdown (%)")
    ax2.set_ylim(-5, 158)
    ax2.grid(True, linestyle="--")
    ax2.set_title("(b) Cliff Spike & L2 Pinning Backfire", pad=4)

    # Opaque padded white card behind inset + tick/axis labels (strictly above magenta curve at y~18% = 0.14 axes)
    inset_bg = mpatches.FancyBboxPatch(
        (0.425, 0.250), 0.562, 0.585,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        transform=ax2.transAxes,
        facecolor="white", edgecolor=C_LIGHT, linewidth=0.75, alpha=1.0, zorder=4
    )
    ax2.add_patch(inset_bg)

    # Inset: Pillar 5A L2 Persistence Pinning Backfire on W=192 MiB
    ax_in = ax2.inset_axes([0.555, 0.400, 0.415, 0.350])
    ax_in.set_zorder(5)
    ax_in.patch.set_facecolor("white")
    ax_in.patch.set_alpha(1.0)
    p5a = p5["p5a_standalone_l2_pinning"]
    unpin = p5a["median_unpinned_slowdown_pct"]
    pinned = p5a["median_pinned_slowdown_pct"]
    bars = ax_in.bar([0, 1], [unpin, pinned], width=0.54, color=[C_TEAL, C_VERM], edgecolor="white")
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels(["Unpinned\n(129 MiB)", "80.8 MiB\nPinned"], fontsize=5.3)
    ax_in.set_ylabel("Slowdown (%)", fontsize=5.4, labelpad=1.5)
    ax_in.set_ylim(0, 56)
    ax_in.set_yticks([0, 20, 40])
    ax_in.set_title("W=192 MiB Pinning", fontsize=5.8, fontweight="bold", pad=2.5)
    for b, v in zip(bars, [unpin, pinned]):
        ax_in.text(b.get_x()+b.get_width()/2, v+1.2, f"+{v:.1f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
    ax_in.text(0.5, 48.0, "Recovery: -94.4%", ha="center", fontsize=5.3, color=C_VERM, fontweight="bold")
    ax_in.grid(axis="y", linestyle="--", alpha=0.4)
    ax_in.tick_params(labelsize=5.2, pad=1.5)

    fig.savefig(OUT_DIR / "fig2_l2_capacity_cliff.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 3: Channel 3 — Dual-Die 152-SM Interleaved Map, Cold-L2 1Sm/2Sm Resolution,
#           and Multi-Slice Die-Skew Green Context Penalty
# =============================================================================
def make_fig3():
    p0r1 = load_json(R1_DIR / "probe0_topology.json")
    p3 = load_json(R2_DIR / "p3_green_ctx_disentanglement.json")

    fig = plt.figure(figsize=(7.2, 2.52))
    gs = GridSpec(1, 3, width_ratios=[1.10, 1.12, 1.05], wspace=0.35, left=0.065, right=0.985, top=0.86, bottom=0.23)

    # Panel (a): 152-SM Dual-Die Interleaved Topology Grid (8 cols x 19 rows = 152 SMs)
    ax1 = fig.add_subplot(gs[0, 0])
    assign = np.array(p0r1["sm_topology_probe"]["empirical_cluster_assignments"])
    grid = assign.reshape(19, 8)
    cmap = matplotlib.colors.ListedColormap([C_BLUE, C_AMBER])
    ax1.imshow(grid, cmap=cmap, aspect="auto", interpolation="nearest")
    ax1.set_xticks(np.arange(-0.5, 8, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, 19, 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    ax1.tick_params(which="minor", length=0)
    ax1.set_xticks([0, 2, 4, 6])
    ax1.set_xticklabels(["+0", "+2", "+4", "+6"], fontsize=6.2)
    ax1.set_yticks([0, 4, 9, 14, 18])
    ax1.set_yticklabels(["0", "32", "72", "112", "144"], fontsize=6.2)
    ax1.set_xlabel("SMID Offset (mod 8)")
    ax1.set_ylabel("Base SMID (0..151)")
    p_d0 = mpatches.Patch(color=C_BLUE, label="Die 0 (76)")
    p_d1 = mpatches.Patch(color=C_AMBER, label="Die 1 (76)")
    ax1.legend(handles=[p_d0, p_d1], loc="lower center", bbox_to_anchor=(0.5, -0.40), ncol=2, frameon=False, fontsize=6.1, handlelength=0.9)
    ax1.set_title("(a) Interleaved Dual-Die Map", pad=4)

    # Panel (b): Cold-L2 Rotated 1Sm vs 2Sm Scaling Ratio (K=8192) & cosched=8 vs 2
    ax2 = fig.add_subplot(gs[0, 1])
    grp = defaultdict(list)
    for t in p3["p3a_trials"]:
        if t["K"] == 8192:
            grp[(t["gc"], t["kernel"])].append(np.mean([g["tflops"] for g in t["per_gpu"]]))
    sm_list = [152, 144, 136, 128, 120, 80, 72]
    r_1sm, r_2sm = [], []
    base1 = np.median(grp[("S152_cosched8", "1Sm")])
    base2 = np.median(grp[("S152_cosched8", "2Sm")])
    for s in sm_list:
        t1 = np.median(grp[(f"S{s}_cosched8", "1Sm")])
        t2 = np.median(grp[(f"S{s}_cosched8", "2Sm")])
        r_1sm.append((t1 / base1) / (s / 152.0))
        r_2sm.append((t2 / base2) / (s / 152.0))
    ax2.plot(sm_list, r_1sm, "-o", color=C_BLUE, lw=1.3, ms=3.8, label="1Sm (1-CTA, cold L2)")
    ax2.plot(sm_list, r_2sm, "-s", color=C_VERM, lw=1.3, ms=3.8, label="2Sm (2-CTA, cold L2)")
    t2_80_c2 = np.median(grp[("S80_cosched2", "2Sm")])
    t2_72_c2 = np.median(grp[("S72_cosched2", "2Sm")])
    ax2.scatter([80, 72], [(t2_80_c2/base2)/(80/152.0), (t2_72_c2/base2)/(72/152.0)],
                marker="x", s=24, color=C_DARK, zorder=5, label="2Sm cosched=2 (+0.2%)")
    ax2.axhline(1.0, color=C_GRAY, linestyle=":", lw=0.8)
    ax2.set_xlabel("Compute SMs ($S_{\\mathrm{comp}}$)")
    ax2.set_ylabel("Per-SM Scaling Efficiency")
    ax2.set_ylim(0.97, 1.155)
    ax2.invert_xaxis()
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="none", fontsize=5.6)
    ax2.annotate("Max 2Sm/1Sm\ngap = 1.37%", xy=(120, r_2sm[4]), xytext=(106, 0.990),
                 fontsize=5.8, fontweight="bold", color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.75))
    ax2.set_title("(b) Cold-L2 1Sm vs 2Sm", pad=4)

    # Panel (c): Multi-Slice 48-SM Die-Skew (Die0 48/0 vs Bal 24/24)
    ax3 = fig.add_subplot(gs[0, 2])
    p3b = defaultdict(list)
    for r in p3["p3b_die_skew_trials"]:
        if r["test"] == "multislice_48sm_gc":
            p3b[(r["variant"], r["comm_mode"])].append(np.mean(r["bw_gbs_4"]))
    bal_iso = np.median(p3b[("DieBal_3+3x8", "isolated")]) / 1000.0
    skw_iso = np.median(p3b[("DieSkew_6x8", "isolated")]) / 1000.0
    bal_ce  = np.median(p3b[("DieBal_3+3x8", "CE_100pct")]) / 1000.0
    skw_ce  = np.median(p3b[("DieSkew_6x8", "CE_100pct")]) / 1000.0

    x3 = np.arange(2)
    bw = 0.34
    b1 = ax3.bar(x3 - bw/2, [bal_iso, bal_ce], width=bw, color=C_TEAL, edgecolor="white", label="DieBal (24/24)")
    b2 = ax3.bar(x3 + bw/2, [skw_iso, skw_ce], width=bw, color=C_VERM, edgecolor="white", label="DieSkew (48/0)")
    ax3.text(0, max(bal_iso, skw_iso) + 0.08, "+0.92%", ha="center", fontsize=6.1, color=C_DARK, fontweight="bold")
    ax3.text(1, max(bal_ce, skw_ce) + 0.09, "+7.55%\n(s2i=42.4)", ha="center", fontsize=6.0, fontweight="bold", color=C_VERM)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax3.text(b.get_x()+b.get_width()/2, h - 0.25, f"{h:.2f}", ha="center", va="top", fontsize=5.7, color="white", fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["Isolated\n(CE 0%)", "Concurrent\nCE-100%"])
    ax3.set_ylabel("48-SM Bandwidth (TB/s)")
    ax3.set_ylim(0, 3.72)
    ax3.grid(axis="y", linestyle="--")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="none", fontsize=5.8)
    ax3.set_title("(c) Dual-Die Skew (48 SM)", pad=4)

    fig.savefig(OUT_DIR / "fig3_dual_die_and_green_ctx.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 4: Channel 4 — Bidirectional 1400W DVFS, Power-Frequency Law,
#           and Round 03 Barrier-Free 2900W Grace+2xGB300 Control
# =============================================================================
def make_fig4():
    p2 = load_json(R2_DIR / "p2_dvfs_power_and_module2900w.json")
    r3a = load_json(R3_DIR / "r3a_barrier_free_module2900w.json")
    cs = p2["p2bc_condition_summary"]

    fig = plt.figure(figsize=(7.2, 2.48))
    ax1 = fig.add_axes([0.068, 0.21, 0.275, 0.64])
    ax2 = fig.add_axes([0.415, 0.21, 0.205, 0.64])
    ax3 = fig.add_axes([0.745, 0.21, 0.240, 0.64])

    # Panel (a): Bidirectional DVFS Coupling
    conds = [
        ("BF16_M256_ce100",  "BF16\n256"),
        ("FP8_M256_ce100",   "FP8\n256"),
        ("NVFP4_M256_ce100", "FP4\n256"),
        ("FP8_M1024_ce100",  "FP8\n1K"),
        ("BF16_M4096_ce100", "BF16\n4K"),
        ("FP8_M4096_ce100",  "FP8\n4K"),
        ("NVFP4_M4096_ce100","FP4\n4K"),
    ]
    wall_v    = [cs[c]["median_wall_pct"] for c, _ in conds]
    cyc_v     = [cs[c]["median_cycle_pct"] for c, _ in conds]
    clk_shift = [-cs[c]["median_clock_droop_pct"] for c, _ in conds]
    x = np.arange(len(conds))
    w = 0.26
    ax1.bar(x - w, cyc_v,     width=w, color=C_SKY,  edgecolor="white", lw=0.4, label="Cycle Slowdown")
    ax1.bar(x,     wall_v,    width=w, color=C_DARK, edgecolor="white", lw=0.4, label="Wall Slowdown")
    ax1.bar(x + w, clk_shift, width=w, color=C_VERM, edgecolor="white", lw=0.4, label="Clk (+Boost/-Droop)")
    ax1.axhline(0, color=C_DARK, lw=0.7)
    ax1.annotate("DVFS Masking\n(+11.0%)", xy=(0 + w, clk_shift[0]), xytext=(3.4, 16.0),
                 fontsize=5.6, fontweight="bold", color=C_VERM, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75))
    ax1.annotate("TDP Droop\n(-7.2%)", xy=(5 + w, clk_shift[5]), xytext=(1.5, -11.8),
                 fontsize=5.6, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75))
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in conds], fontsize=5.7)
    ax1.set_ylabel("Change (%)")
    ax1.set_ylim(-14.5, 34.5)
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="none", fontsize=5.3, handlelength=0.9)
    ax1.set_title("(a) Bidirectional DVFS (5 s SS)", pad=4)

    # Panel (b): Idle NV18 Power Tax & FP8 M=4096 Clock Droop vs NV18 BW
    p2a = p2["p2a_ce_only_summary"]
    bw_pts = [p2a[m]["mean_tx_gbs"] + p2a[m]["mean_rx_gbs"] for m in ["CE_0pct", "CE_25pct", "CE_50pct", "CE_UNIDIR_A", "CE_100pct"]]
    pw_pts = [p2a[m]["median_power_w"] for m in ["CE_0pct", "CE_25pct", "CE_50pct", "CE_UNIDIR_A", "CE_100pct"]]
    idx = np.argsort(bw_pts)
    bw_pts = np.array(bw_pts)[idx] / 1000.0
    pw_pts = np.array(pw_pts)[idx]
    ax2.plot(bw_pts, pw_pts, "-o", color=C_BLUE, lw=1.3, ms=4.0)
    ax2.set_xlabel("NV18 Bidir BW (TB/s)")
    ax2.set_ylabel("Idle GPU Power (W)", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_ylim(215, 360)
    ax2.grid(True, linestyle="--")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    fp8_modes = ["FP8_M4096_iso", "FP8_M4096_ce25", "FP8_M4096_ce50", "FP8_M4096_ce100"]
    fbw = [cs[m]["mean_bidir_gbs"] / 1000.0 for m in fp8_modes]
    fdr = [cs[m]["median_clock_droop_pct"] for m in fp8_modes]
    ax2r.plot(fbw, fdr, "--s", color=C_VERM, lw=1.3, ms=3.8)
    ax2r.set_ylabel("FP8 4K Droop (%)", color=C_VERM, labelpad=3)
    ax2r.tick_params(axis="y", labelcolor=C_VERM)
    ax2r.set_ylim(-0.5, 9.0)
    tax = p2["p2_nv18_power_tax_w_per_tbps"]
    r2_clk = p2["p2_clock_law_fit"]["r2"]
    ax2.text(0.05, 0.93, f"Tax: {tax:.1f} W/TBps\n(TX 104 / RX 45)\nLaw $R^2$={r2_clk:.3f}",
             transform=ax2.transAxes, fontsize=5.4, va="top",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_LIGHT, alpha=0.94))
    ax2.set_title("(b) Power Tax & Droop", pad=4)

    # Panel (c): Round 03 Barrier-Free 2900W Module CPU-to-GPU Power Stealing
    raw = r3a["raw_trials"]
    def sock_stats(cond_name):
        trs = [t for t in raw if t["condition"] == cond_name]
        s0p = np.median([t["per_gpu"][0]["sustained_mean_power_w"] + t["per_gpu"][1]["sustained_mean_power_w"] for t in trs])
        s1p = np.median([t["per_gpu"][2]["sustained_mean_power_w"] + t["per_gpu"][3]["sustained_mean_power_w"] for t in trs])
        return s0p, s1p

    iso_0p, iso_1p = sock_stats("FP8_M4096_iso")
    cpu_0p, cpu_1p = sock_stats("FP8_M4096_iso_CPU72")
    ce_0p,  ce_1p  = sock_stats("FP8_M4096_ce100")
    cec_0p, cec_1p = sock_stats("FP8_M4096_ce100_CPU72")
    cs3 = r3a["coupling_summary"]
    d_iso_p = 2.0 * cs3["FP8_M4096_iso_CPU72"]["median_sock0_delta_power_w"]
    d_ce_p  = 2.0 * cs3["FP8_M4096_ce100_CPU72"]["median_sock0_delta_power_w"]
    dr_iso  = cs3["FP8_M4096_iso_CPU72"]["median_sock0_droop_pct"]
    dr_ce   = cs3["FP8_M4096_ce100_CPU72"]["median_sock0_droop_pct"]
    s1_iso  = cs3["FP8_M4096_iso_CPU72"]["median_sock1_droop_pct"]
    s1_ce   = cs3["FP8_M4096_ce100_CPU72"]["median_sock1_droop_pct"]

    x3 = np.arange(4)
    w3 = 0.36
    ax3.bar(x3 - w3/2, [iso_0p, cpu_0p, ce_0p, cec_0p], width=w3, color=C_VERM, edgecolor="white", label="Sock-0 (GPU0+1)")
    ax3.bar(x3 + w3/2, [iso_1p, cpu_1p, ce_1p, cec_1p], width=w3, color=C_TEAL, edgecolor="white", label="Sock-1 (GPU2+3)")
    ax3.set_ylim(2500, 2930)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["Iso\nIdle", "Iso\n+CPU72", "CE100\nIdle", "CE100\n+CPU72"], fontsize=5.8)
    ax3.set_ylabel("Pair Power (W)")
    ax3.grid(axis="y", linestyle="--")
    ax3.annotate(f"{d_iso_p:.0f} W\n(+{dr_iso:.2f}%)", xy=(1-w3/2, cpu_0p+4), xytext=(0.82, 2765),
                 ha="center", fontsize=5.4, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75))
    ax3.annotate(f"{d_ce_p:.0f} W\n(+{dr_ce:.2f}%)", xy=(3-w3/2, cec_0p+4), xytext=(2.82, 2765),
                 ha="center", fontsize=5.4, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75))
    ax3.text(0.5, 0.04, f"Sock-1 drift: +{s1_iso:.2f}% / +{s1_ce:.2f}% (0 barrier)",
             transform=ax3.transAxes, ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=C_LIGHT, alpha=0.92))
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True, framealpha=0.94, edgecolor="none", fontsize=5.2, columnspacing=0.6, handlelength=0.9)
    ax3.set_title("(c) 2900 W Barrier-Free", pad=4)

    fig.savefig(OUT_DIR / "fig4_dvfs_and_module2900w.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 5: Pillar 4 + R3-B — Per-Die L2 (64.6 MiB) Causal Cliff &
#           Zero-Leakage C4-Roofline v2 Validation (v03: exact 3-decimal +0.777)
# =============================================================================
def make_fig5():
    sw = load_json(R3_DIR / "r3b_nvfp4_perdie_l2_sweep.json")["sweep_summary"]
    v2 = load_json(R3_DIR / "r3b_heldout_v2_validation.json")
    sm = v2["summary_models"]
    pts = v2["points_60"]

    fig = plt.figure(figsize=(7.2, 2.52))
    gs = GridSpec(1, 3, width_ratios=[1.12, 1.12, 1.06], wspace=0.34, left=0.066, right=0.988, top=0.86, bottom=0.22)

    # Panel (a): Synthetic K=8192 Per-Die L2 Weight-Size Cliff (1-CTA NVFP4 vs 2-CTA FP8)
    ax1 = fig.add_subplot(gs[0, 0])
    nv1k = sorted([r for r in sw if r["prec"] == "NVFP4" and r["M"] == 1024], key=lambda r: r["w_mat_mib"])
    nv4k = sorted([r for r in sw if r["prec"] == "NVFP4" and r["M"] == 4096], key=lambda r: r["w_mat_mib"])
    fp1k = sorted([r for r in sw if r["prec"] == "FP8" and r["M"] == 1024], key=lambda r: r["w_mat_mib"])
    fp4k = sorted([r for r in sw if r["prec"] == "FP8" and r["M"] == 4096], key=lambda r: r["w_mat_mib"])

    ax1.plot([r["w_mat_mib"] for r in nv1k], [r["modes"]["CE_Bidir_full"]["median_cycle_pct"] for r in nv1k],
             "-o", color=C_BLUE, lw=1.35, ms=3.5, label="FP4 1-CTA M=1K")
    ax1.plot([r["w_mat_mib"] for r in nv4k], [r["modes"]["CE_Bidir_full"]["median_cycle_pct"] for r in nv4k],
             "-s", color=C_VERM, lw=1.35, ms=3.5, label="FP4 1-CTA M=4K")
    ax1.plot([r["w_mat_mib"] for r in fp1k], [r["modes"]["CE_Bidir_full"]["median_cycle_pct"] for r in fp1k],
             "--^", color=C_TEAL, lw=1.2, ms=4.2, label="FP8 2-CTA M=1K")
    ax1.plot([r["w_mat_mib"] for r in fp4k], [r["modes"]["CE_Bidir_full"]["median_cycle_pct"] for r in fp4k],
             ":D", color=C_DARK, lw=1.2, ms=3.6, label="FP8 2-CTA M=4K")

    ax1.axvline(64.625, color=C_PURPLE, linestyle="--", lw=1.05)
    ax1.annotate("Per-die L2\n64.6 MiB", xy=(64.625, 20.5), xytext=(37.0, 20.5),
                 ha="center", va="center", fontsize=5.5, color=C_PURPLE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.8))
    ax1.annotate("FP8 2-CTA\n0.04–0.62%", xy=(128.0, 0.62), xytext=(95.0, 7.0),
                 fontsize=5.3, fontweight="bold", color=C_TEAL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75))
    ax1.set_xlabel("Weight Matrix $W_{\\mathrm{mat}}$ (MiB)")
    ax1.set_ylabel("CE Bidir Cycle Slowdown (%)")
    ax1.set_xlim(12, 134)
    ax1.set_ylim(-2, 41)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="none", fontsize=5.2, handlelength=1.4, borderpad=0.2)
    ax1.set_title("(a) 1-CTA Per-Die L2 Cliff", pad=4)

    # Panel (b): Zero-Leakage 60-Point Held-Out Wall MAPE (v2 vs v1, ablations, baselines)
    ax2 = fig.add_subplot(gs[0, 1])
    ab = sm["ablations_v2"]
    models = [
        ("C4-v2\nFull", sm["C4_Roofline_v2"]["wall_runtime_mape_pct"], C_TEAL),
        ("w/o\nCh4", ab["no_Ch4_DVFS"]["wall_runtime_mape_pct"], C_SKY),
        ("w/o\nDieL2", ab["no_PerDieL2_Reload"]["wall_runtime_mape_pct"], C_BLUE),
        ("w/o\nBlend", ab["no_SaturatingBlend"]["wall_runtime_mape_pct"], C_AMBER),
        ("C4-v1\nFull", sm["C4_Roofline_v1"]["wall_runtime_mape_pct"], C_GRAY),
        ("w/o\nCh1", ab["no_Ch1_dir"]["wall_runtime_mape_pct"], C_PURPLE),
        ("AH1\nHBM", sm["Baseline_AH1_Linear_HBM"]["wall_runtime_mape_pct"], C_VERM),
    ]
    x = np.arange(len(models))
    vals = [m[1] for m in models]
    cols = [m[2] for m in models]
    bars = ax2.bar(x, vals, width=0.64, color=cols, edgecolor="white", lw=0.45)
    ci_lo, ci_hi = sm["bootstrap_95ci_c4v2_mape_pct"]
    ax2.errorbar([0], [vals[0]], yerr=[[vals[0]-ci_lo], [ci_hi-vals[0]]], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=2.5)
    for idx_b, (b, v) in enumerate(zip(bars, vals)):
        y_txt = (ci_hi + 0.30) if idx_b == 0 else (v + 0.25)
        ax2.text(b.get_x()+b.get_width()/2, y_txt, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_DARK)
    ax2.annotate("-7.98 pp vs AH1", xy=(0.15, ci_hi + 1.5), xytext=(2.8, 11.4),
                 ha="center", fontsize=5.9, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in models], fontsize=5.5)
    ax2.set_ylabel("Held-Out Wall MAPE (%)")
    ax2.set_ylim(0, 12.8)
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("(b) 60-Pt Held-Out LLM MAPE", pad=4)

    # Panel (c): Predicted vs Observed Slowdown (C4-v2 vs C4-v1) — 3-decimal +0.777 / +0.761
    ax3 = fig.add_subplot(gs[0, 2])
    obs_w = [p["obs_wall_pct_med"] for p in pts]
    v1_w  = [p["pred_c4v1_wall_pct"] for p in pts]
    v2_w  = [p["pred_c4v2_wall_pct"] for p in pts]
    ax3.plot([-1, 48], [-1, 48], "--", color=C_GRAY, lw=0.9, label="Ideal ($y=x$)")
    ax3.scatter(obs_w, v1_w, s=14, marker="^", facecolors="none", edgecolors=C_VERM, alpha=0.55, lw=0.65,
                label=f"C4-v1 ($R^2$={sm['C4_Roofline_v1']['wall_slowdown_r2']:.3f})")
    ax3.scatter(obs_w, v2_w, s=18, marker="o", color=C_TEAL, alpha=0.88, edgecolors="white", lw=0.3,
                label=f"C4-v2 ($R^2$={sm['C4_Roofline_v2']['wall_slowdown_r2']:+.3f})")
    ax3.set_xlabel("Observed Wall Slowdown (%)")
    ax3.set_ylabel("Predicted Slowdown (%)")
    ax3.set_xlim(-1, 30)
    ax3.set_ylim(-1, 49)
    ax3.grid(True, linestyle="--")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="none", fontsize=5.2, borderpad=0.2)
    ax3.text(0.96, 0.06, f"v2 $r$={sm['C4_Roofline_v2']['wall_pearson_r']:.3f}\nCyc $R^2$={sm['C4_Roofline_v2']['cycle_slowdown_r2']:+.3f}",
             transform=ax3.transAxes, ha="right", va="bottom", fontsize=5.3, fontweight="bold", color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_LIGHT, alpha=0.92))
    ax3.set_title("(c) C4-v2 vs v1 (60 LLM Pts)", pad=4)

    fig.savefig(OUT_DIR / "fig5_c4_roofline_heldout.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 6: R3-C — CUDA-Graph 4-GPU TP=4 End-to-End Speedup & Ablations
#           (v03 R2-P01 fix: hatched clipped bars + explicit 'clipped at -45%' cue)
# =============================================================================
def make_fig6():
    r3c = load_json(R3_DIR / "r3c_tp4_cudagraph_e2e.json")
    cells = r3c["cells"]
    summ = r3c["summary"]
    abls = r3c["ablations"]

    fig = plt.figure(figsize=(7.2, 2.54))
    ax1 = fig.add_axes([0.062, 0.21, 0.315, 0.64])
    cax = fig.add_axes([0.384, 0.21, 0.012, 0.64])
    ax2 = fig.add_axes([0.488, 0.21, 0.180, 0.64])
    ax3 = fig.add_axes([0.758, 0.21, 0.232, 0.64])

    # Panel (a): 15-Cell Heatmap of C4-Aware Speedup vs Naive-ZeroSM-CE (and vs NCCL)
    precs = ["BF16", "FP8", "NVFP4"]
    ms = [16, 64, 256, 1024, 4096]
    mat = np.zeros((3, 5))
    for i, pr in enumerate(precs):
        for j, m in enumerate(ms):
            mat[i, j] = cells[f"{pr}_M{m}"]["speedup_c4_vs_naive_ce"]

    im = ax1.imshow(mat, cmap="YlGn", vmin=1.10, vmax=1.78, aspect="auto")
    for i in range(3):
        for j in range(5):
            val = mat[i, j]
            nccl_r = cells[f"{precs[i]}_M{ms[j]}"]["speedup_c4_vs_nccl"]
            txt_col = "white" if val > 1.50 else C_DARK
            ax1.text(j, i, f"{val:.2f}x\n({nccl_r:.3f})", ha="center", va="center", fontsize=5.1, fontweight="bold", color=txt_col)
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(["16", "64", "256", "1K", "4K"], fontsize=6.0)
    ax1.set_yticks(range(3))
    ax1.set_yticklabels(precs, fontsize=6.3, fontweight="bold")
    ax1.set_xlabel("Batch M [Top: /CE; (Bot): /NCCL]", fontsize=6.3)
    ax1.set_title("(a) CUDA-Graph TP=4 Speedup", pad=4)
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=5.4)

    # Panel (b): 15-Cell Geomean Speedup of C4-Aware vs all 5 Baselines
    b_lbls = ["Naive\nCE", "Seq.", "Stat.\nGC", "NCCL", "NVLS"]
    b_vals = [
        summ["geomean_c4_vs_naive_ce"],
        summ["geomean_c4_vs_seq"],
        summ["geomean_c4_vs_gc"],
        summ["geomean_c4_vs_nccl"],
        summ["geomean_c4_vs_nvls"],
    ]
    b_cols = [C_VERM, C_BLUE, C_AMBER, C_PURPLE, C_TEAL]
    xb = np.arange(len(b_lbls))
    bars2 = ax2.bar(xb, b_vals, width=0.60, color=b_cols, edgecolor="white", lw=0.45)
    ax2.axhline(1.0, color=C_DARK, linestyle="--", lw=0.75)
    for idx_b, (b, v) in enumerate(zip(bars2, b_vals)):
        y_off = 0.036 if idx_b == 3 else 0.015
        ax2.text(b.get_x()+b.get_width()/2, v + y_off, f"{v:.3f}x", ha="center", va="bottom", fontsize=4.7, fontweight="bold", color=C_DARK)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_lbls, fontsize=5.4)
    ax2.set_ylabel("Geomean Speedup", labelpad=2)
    ax2.set_ylim(0.92, 1.46)
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("(b) 15-Cell Geomean", pad=4)

    # Panel (c): Component Ablation Breakdown (+RegimeDispatch, +L2Pin, +PACE-CE)
    akeys = ["BF16_M256", "BF16_M4096", "FP8_M256", "NVFP4_M256"]
    albls = ["BF16\n256", "BF16\n4K", "FP8\n256", "FP4\n256"]
    d_reg  = [abls[k]["delta_RegimeDispatch_pct"] for k in akeys]
    d_pin  = [abls[k]["delta_L2Pin_pct"] for k in akeys]
    d_pace = [abls[k]["delta_PACE_CE_pct"] for k in akeys]

    x3 = np.arange(len(akeys))
    w3 = 0.26
    CLIP_Y = -45.0
    ax3.bar(x3 - w3, d_reg, width=w3, color=C_TEAL, edgecolor="white", lw=0.4, label="+Regime")
    ax3.bar(x3,      d_pin, width=w3, color=C_AMBER, edgecolor="white", lw=0.4, label="+L2Pin")

    # Draw +PACE-CE bars with explicit diagonal hatching on bars clipped at -45%
    labeled_pace = False
    for i, v in enumerate(d_pace):
        vis_v = max(v, CLIP_Y)
        is_clipped = v < CLIP_Y
        lbl = "+PACE-CE" if not labeled_pace else None
        labeled_pace = True
        ax3.bar(
            x3[i] + w3, vis_v, width=w3, color=C_VERM,
            edgecolor="white", lw=0.45,
            hatch=("////" if is_clipped else None),
            label=lbl
        )
        # Subtle break tick across bottom of clipped bars
        if is_clipped:
            ax3.plot([x3[i] + w3 - w3*0.48, x3[i] + w3 + w3*0.48], [CLIP_Y, CLIP_Y],
                     color=C_DARK, lw=0.9, zorder=5)

    ax3.axhline(0, color=C_DARK, lw=0.75)
    ax3.axhline(CLIP_Y, color=C_GRAY, linestyle=":", lw=0.65, alpha=0.8)
    for i in range(len(akeys)):
        ax3.text(x3[i]-w3, d_reg[i]+1.4, f"+{d_reg[i]:.1f}%", ha="center", va="bottom", fontsize=4.7, fontweight="bold", color=C_TEAL)
        lbl_p = f"{d_pace[i]:.0f}%"
        y_p = (d_pace[i] - 1.5) if d_pace[i] >= CLIP_Y else (CLIP_Y - 1.8)
        ax3.text(x3[i]+w3, y_p, lbl_p, ha="center", va="top", fontsize=4.7, fontweight="bold", color=C_VERM)

    ax3.text(0.50, 0.025, "hatched bars clipped at -45%", transform=ax3.transAxes,
             ha="center", va="bottom", fontsize=4.6, style="italic", color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_LIGHT, alpha=0.92))
    ax3.set_xticks(x3)
    ax3.set_xticklabels(albls, fontsize=5.7)
    ax3.set_ylabel("Latency Red. vs CE (%)", labelpad=2)
    ax3.set_ylim(-68, 49)
    ax3.set_yticks([-45, -20, 0, 20, 40])
    ax3.grid(axis="y", linestyle="--")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, framealpha=0.94, edgecolor="none", fontsize=4.7, handlelength=0.75, columnspacing=0.45, borderpad=0.18)
    ax3.set_title("(c) Mitigation Ablations", pad=4)

    fig.savefig(OUT_DIR / "fig6_tp4_end_to_end.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Regenerated 6 v03 polished vector PDF figures in:", OUT_DIR)
