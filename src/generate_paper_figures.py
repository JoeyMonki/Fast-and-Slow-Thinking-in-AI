"""
Single-command reproducible generator for ALL 4 camera-ready English paper figures:
  - paper/figures/fig1_architecture.{png,pdf,svg}
  - paper/figures/fig2_scaling_curves.{png,pdf}
  - paper/figures/fig3_pareto_tradeoff.{png,pdf}
  - paper/figures/fig4_mechanistic_diagnostics.{png,pdf}

Strictly 100% English (zero CJK characters), DejaVu Sans + TeX mathtext, 300 DPI PNG + vector PDF.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np


def configure_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _box(ax, x, y, w, h, fc, ec, lw=1.4, r=0.6, z=3, ls="-", alpha=1.0):
    b = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z,
    )
    ax.add_patch(b)
    return b


def _arrow(ax, p1, p2, color="#1e293b", lw=1.35, style="-|>", rad=0.0, ls="-", ms=10.5, z=5):
    a = FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=ms, color=color,
        linewidth=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=z,
    )
    ax.add_patch(a)
    return a


def _add_node(ax, cx, cy, r=0.82, z=6):
    c = Circle((cx, cy), r, facecolor="#ffffff", edgecolor="#1e293b", linewidth=1.45, zorder=z)
    ax.add_patch(c)
    ax.text(cx, cy - 0.02, "+", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0f172a", zorder=z + 1)


# =============================================================================
# FIGURE 0 (PAGE 1 TEASER): SINGLE-COLUMN OVERVIEW MATCHING 2611.18856v2 FIG 1
# =============================================================================
def make_fig0_teaser(results_json: Path, out_dir: Path) -> None:
    data = json.loads(results_json.read_text(encoding="utf-8"))["models"]

    fig = plt.figure(figsize=(5.3, 5.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.05], hspace=0.28)

    # Top subplot (a): Reallocate-in-Place vs Fast-Slow Loop-MoE diagram
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    # Left column: Reallocate-in-Place
    ax.text(24.0, 55.2, "Adaptive Reallocation", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#475569")
    ax.plot([2, 46], [51.8, 51.8], color="#94a3b8", lw=1.1)
    _box(ax, 2, 39.5, 44, 10.0, "#f8fafc", "#94a3b8", lw=1.1, r=1.8)
    ax.text(24.0, 46.2, "Skip Easy -> Reinvest In-Place", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#334155")
    ax.text(24.0, 42.3, "D1 Exit / D2 Width / E2 Depth", ha="center", va="center", fontsize=6.2, color="#64748b")
    _arrow(ax, (24.0, 39.5), (24.0, 33.2), color="#64748b", lw=1.1, ms=8.5)
    _box(ax, 2, 22.4, 44, 10.6, "#fef2f2", "#dc2626", lw=1.1, r=1.8)
    ax.text(24.0, 29.4, "100M Tokens @ 12.97 PF", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#991b1b")
    ax.text(24.0, 25.4, "Concave floor & aleatoric LM tax", ha="center", va="center", fontsize=6.0, color="#b91c1c")
    _arrow(ax, (24.0, 22.4), (24.0, 16.0), color="#dc2626", lw=1.1, ms=8.5)
    _box(ax, 2, 5.8, 44, 10.0, "#fee2e2", "#ef4444", lw=1.1, r=1.8)
    ax.text(24.0, 12.4, "0 / 3 Seeds Beat C0 or C1", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#991b1b")
    ax.text(24.0, 8.5, "Val Loss: 3.047 - 3.139", ha="center", va="center", fontsize=6.2, color="#7f1d1d")

    # Right column: Fast-Slow Loop-MoE (Ours)
    ax.text(76.0, 55.2, "Fast-Slow Loop-MoE (Ours)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0f766e")
    ax.plot([54, 98], [51.8, 51.8], color="#0d9488", lw=1.4)
    _box(ax, 54, 39.5, 44, 10.0, "#ecfdf5", "#0d9488", lw=1.25, r=1.8)
    ax.text(76.0, 46.2, "16 Zero-Skip + 2x Block Loop", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#065f46")
    ax.text(76.0, 42.3, "Avg 0.99 FFN steps (-18% FLOPs)", ha="center", va="center", fontsize=6.1, color="#047857")
    _arrow(ax, (76.0, 39.5), (76.0, 33.2), color="#0d9488", lw=1.25, ms=8.5)
    _box(ax, 54, 22.4, 44, 10.6, "#eff6ff", "#0284c7", lw=1.25, r=1.8)
    ax.text(76.0, 29.4, "122.4M Tokens @ 12.97 PF", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#075985")
    ax.text(76.0, 25.4, "+22.4% data & steps (Skip-to-Scale)", ha="center", va="center", fontsize=5.95, color="#0369a1")
    _arrow(ax, (76.0, 22.4), (76.0, 16.0), color="#0284c7", lw=1.25, ms=8.5)
    _box(ax, 54, 5.8, 44, 10.0, "#dbeafe", "#2563eb", lw=1.35, r=1.8)
    ax.text(76.0, 12.4, "3 / 3 Seeds Sweep All 11 Rivals", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#1e3a8a")
    ax.text(76.0, 8.5, "Loss 2.992 | Slow 79.6% | 6.4GB", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#1d4ed8")

    ax.text(50.0, 1.2, "(a) Reallocate-in-Place vs. Skip-to-Scale under Matched 12.97 PF", ha="center", va="center", fontsize=7.6, color="#334155")

    # Bottom subplot (b): Dual horizontal bar comparison (Val Loss & Slow Reasoning)
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.42)
    ax_l = fig.add_subplot(gs_bot[0])
    ax_r = fig.add_subplot(gs_bot[1])

    picks = [
        ("c1_block_early_exit", "D1 Exit", "#cbd5e1"),
        ("c1_dyn_width", "D2 Width", "#cbd5e1"),
        ("c0_vanilla_moe", "C0 MoE", "#94a3b8"),
        ("c1_block_loop", "C1 Loop", "#60a5fa"),
        ("c1c2_loop_skip", "FS-Loop", "#0d9488"),
    ]
    y = np.arange(len(picks))
    losses = [data[k]["val_loss_mean"] for k, _, _ in picks]
    slows = [data[k]["slow_acc_mean"] for k, _, _ in picks]
    cols = [c for _, _, c in picks]
    lbls = [l for _, l, _ in picks]

    bars_l = ax_l.barh(y, losses, height=0.62, color=cols, edgecolor="#334155", lw=0.6)
    ax_l.set_xlim(2.97, 3.095)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(lbls, fontsize=7.2)
    ax_l.set_xlabel("Val Loss (lower = better)", fontsize=7.2)
    ax_l.tick_params(axis="x", labelsize=6.8)
    ax_l.grid(True, axis="x", alpha=0.28, linestyle="--")
    for i, v in enumerate(losses):
        ax_l.text(v + 0.003, i, f"{v:.3f}", va="center", ha="left", fontsize=6.7, fontweight="bold" if i == 4 else "normal", color="#0f766e" if i == 4 else "#334155")
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    bars_r = ax_r.barh(y, slows, height=0.62, color=cols, edgecolor="#334155", lw=0.6)
    ax_r.set_xlim(70, 84.5)
    ax_r.set_yticks(y)
    ax_r.set_yticklabels(lbls, fontsize=7.2)
    ax_r.set_xlabel("Slow Exam Acc (%)", fontsize=7.2)
    ax_r.tick_params(axis="x", labelsize=6.8)
    ax_r.grid(True, axis="x", alpha=0.28, linestyle="--")
    for i, v in enumerate(slows):
        ax_r.text(v + 0.4, i, f"{v:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold" if i == 4 else "normal", color="#0f766e" if i == 4 else "#334155")
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    fig.text(0.5, 0.01, "(b) 3-Seed Equal-FLOPs Comparison at 12.97 PF (p = 0.015 vs C1)", ha="center", va="center", fontsize=7.4, color="#334155")

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig0_teaser.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


# =============================================================================
# FIGURE 1: TRANSFORMER-PAPER ARCHITECTURE DIAGRAM (100% ENGLISH)
# =============================================================================
def make_fig1_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(17.2, 11.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68.5)
    ax.axis("off")

    ax.text(
        50.0, 66.5,
        "Fast-Slow Loop-MoE: Whole-Block Iterative Looping with Zero-Compute Skip Routing",
        ha="center", va="center", fontsize=15.2, fontweight="bold", color="#0f172a",
    )
    ax.text(
        50.0, 64.2,
        r"40.56M Params  $\cdot$  12.97 PF Equal-Compute Champion  $\cdot$  Val Loss $2.9916 \pm 0.0010$  $\cdot$  Slow Reasoning 79.6%  $\cdot$  Peak VRAM 6.40 GB",
        ha="center", va="center", fontsize=9.5, color="#475569",
    )

    # Panel (a): Macro Architecture (Bottom -> Top, Transformer Paper Figure 1 Style)
    _box(ax, 1.0, 1.5, 47.6, 60.8, "#ffffff", "#cbd5e1", lw=1.1, r=1.0, z=1)
    ax.text(2.3, 60.7, "(a) Overall Architecture (Transformer Paper Style)", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#0f172a")

    xc, bw = 25.4, 24.4
    bx = xc - bw / 2.0

    ax.text(xc, 2.9, "Inputs (Bilingual Token Sequence, T = 512)", ha="center", va="center", fontsize=9.1, style="italic", color="#334155")
    _arrow(ax, (xc, 3.85), (xc, 5.55))

    _box(ax, bx, 5.55, bw, 3.35, "#fce7f3", "#db2777", lw=1.4, r=0.55)
    ax.text(xc, 7.75, "Token Embedding", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#831843")
    ax.text(xc, 6.4, r"Vocab $16,384 \times d = 384$ (Weight-Tied with LM Head)", ha="center", va="center", fontsize=7.6, color="#9d174d")
    _arrow(ax, (xc, 8.9), (xc, 10.35))

    _box(ax, bx, 10.35, bw, 4.25, "#ede9fe", "#7c3aed", lw=1.4, r=0.55)
    ax.text(xc, 13.45, "Prelude Dense Block (Layer 0)", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#4c1d95")
    ax.text(xc, 12.05, r"RMSNorm $\rightarrow$ Causal Attn (RoPE, 6H) + Res", ha="center", va="center", fontsize=7.5, color="#5b21b6")
    ax.text(xc, 11.05, r"RMSNorm $\rightarrow$ Dense SwiGLU ($d_{\mathrm{ff}} = 1536$) + Res", ha="center", va="center", fontsize=7.5, color="#5b21b6")

    # Input anchor tap
    _arrow(ax, (xc, 14.6), (xc, 19.6))
    ax.plot([xc], [16.05], marker="o", markersize=4.5, color="#0284c7", zorder=7)
    ax.plot([xc, 4.9, 4.9], [16.05, 16.05, 21.8], color="#0284c7", lw=1.35, ls="--", zorder=5)
    _arrow(ax, (4.9, 21.8), (bx + 0.8, 21.8), color="#0284c7", lw=1.35, ls="--", ms=10.0)
    ax.text(
        4.9, 18.85, r"$x_{\mathrm{anchor}}$" + "\n" + r"($p \geq 1$)",
        ha="center", va="center", fontsize=7.6, fontweight="bold",
        color="#0369a1", bbox=dict(boxstyle="round,pad=0.22", facecolor="#e0f2fe", edgecolor="#7dd3fc", lw=0.8), zorder=8,
    )

    # Shaded Core
    _box(ax, 8.2, 17.6, 39.2, 29.7, "#f8fafc", "#64748b", lw=1.6, r=1.0, z=2)
    ax.text(9.3, 46.05, "Fast-Slow Looped Core", ha="left", va="center", fontsize=9.1, fontweight="bold", color="#1e293b", zorder=4)
    ax.text(46.3, 46.05, "2 Phys Layers × 2 Loops = 4 Passes", ha="right", va="center", fontsize=8.2, fontweight="bold", color="#475569", zorder=4)

    ax.text(
        4.6, 33.8, "2 Phys\n×\n2 Loops\n(4 Passes)", ha="center", va="center",
        fontsize=8.3, fontweight="bold", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f1f5f9", edgecolor="#94a3b8", lw=1.0), zorder=6,
    )

    # Attention residual bypass
    ax.plot([xc], [19.4], marker="o", markersize=3.8, color="#1e293b", zorder=7)
    ax.plot([xc, 39.6, 39.6], [19.4, 19.4, 30.8], color="#1e293b", lw=1.25, zorder=5)
    _arrow(ax, (39.6, 30.8), (xc + 0.9, 30.8), lw=1.25, ms=9.5)

    _box(ax, bx + 0.8, 20.6, bw - 1.6, 2.3, "#e0f2fe", "#0284c7", lw=1.15, r=0.45)
    ax.text(xc, 21.75, r"Anchor Inject: $h + \beta_p \cdot x_{\mathrm{anchor}}$ ($p = 1, 2, 3$)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#075985")
    _arrow(ax, (xc, 22.9), (xc, 23.7), ms=9.0)

    _box(ax, bx + 2.2, 23.7, bw - 4.4, 1.9, "#fef9c3", "#ca8a04", lw=1.15, r=0.4)
    ax.text(xc, 24.65, r"$\mathrm{Iter\text{-}RMSNorm}_p$ (Per-Pass)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#713f12")
    _arrow(ax, (xc, 25.6), (xc, 26.35), ms=9.0)

    _box(ax, bx, 26.35, bw, 3.1, "#ffedd5", "#ea580c", lw=1.45, r=0.55)
    ax.text(xc, 28.5, "Causal Self-Attention (RoPE, 6 Heads)", ha="center", va="center", fontsize=9.1, fontweight="bold", color="#9a3412")
    ax.text(xc, 27.25, r"Shared Physical Weights $W_{\mathrm{attn}}^{(l)}$ ($l \in \{1, 2\}$)", ha="center", va="center", fontsize=7.5, color="#c2410c")
    _arrow(ax, (xc, 29.45), (xc, 30.0), ms=8.5)
    ax.text(xc - 3.3, 29.85, r"$\times\,\alpha_{\mathrm{attn},p}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#9a3412")

    _add_node(ax, xc, 30.8)
    _arrow(ax, (xc, 31.65), (xc, 33.4), ms=9.0)

    # MoE residual bypass
    ax.plot([xc], [32.4], marker="o", markersize=3.8, color="#1e293b", zorder=7)
    ax.plot([xc, 39.6, 39.6], [32.4, 32.4, 43.2], color="#1e293b", lw=1.25, zorder=5)
    _arrow(ax, (39.6, 43.2), (xc + 0.9, 43.2), lw=1.25, ms=9.5)

    _box(ax, bx + 2.2, 33.4, bw - 4.4, 1.85, "#fef9c3", "#ca8a04", lw=1.15, r=0.4)
    ax.text(xc, 34.33, r"$\mathrm{Iter\text{-}RMSNorm}_p$ (Per-Pass)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#713f12")
    _arrow(ax, (xc, 35.25), (xc, 35.95), ms=9.0)

    _box(ax, bx, 35.95, bw, 5.4, "#dbeafe", "#2563eb", lw=2.0, r=0.6)
    ax.text(xc, 40.35, "Fast-Slow Skip-MoE Layer", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1e3a8a")
    ax.text(xc, 39.0, r"Per-Pass $\mathrm{Router}_p$: Top-2 / 32 Slots", ha="center", va="center", fontsize=7.9, color="#1d4ed8")
    ax.text(xc, 37.85, r"16 Real SwiGLU Experts + 16 Zero-Skip ($\varnothing$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0f766e")
    ax.text(xc, 36.75, r"Shared Experts $E_{1..16}^{(l)}$  $\cdot$  Avg ~0.99 steps/pass", ha="center", va="center", fontsize=7.3, color="#334155")
    _arrow(ax, (xc, 41.35), (xc, 42.35), ms=8.5)
    ax.text(xc - 3.1, 41.95, r"$\times\,\alpha_{\mathrm{ffn},p}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1d4ed8")

    _add_node(ax, xc, 43.2)

    # Loop-back path
    ax.plot([xc, 43.9], [44.55, 44.55], color="#2563eb", lw=1.8, zorder=5)
    ax.plot([43.9, 43.9], [44.55, 18.55], color="#2563eb", lw=1.8, zorder=5)
    _arrow(ax, (43.9, 18.55), (xc + 0.3, 18.55), color="#2563eb", lw=1.8, ms=11.0)
    ax.text(
        43.9, 31.6, "Loop × 2\nIterative\nRefinement", ha="center", va="center",
        fontsize=7.7, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#3b82f6", lw=1.1), zorder=8,
    )

    _arrow(ax, (xc, 44.05), (xc, 48.35))

    _box(ax, bx, 48.35, bw, 4.05, "#ede9fe", "#7c3aed", lw=1.4, r=0.55)
    ax.text(xc, 51.3, "Coda Dense Block (Layer 5)", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#4c1d95")
    ax.text(xc, 49.9, r"RMSNorm $\rightarrow$ Causal Attn (RoPE, 6H) + Res", ha="center", va="center", fontsize=7.5, color="#5b21b6")
    ax.text(xc, 48.95, r"RMSNorm $\rightarrow$ Dense SwiGLU ($d_{\mathrm{ff}} = 1536$) + Res", ha="center", va="center", fontsize=7.5, color="#5b21b6")
    _arrow(ax, (xc, 52.4), (xc, 53.65))

    _box(ax, bx, 53.65, bw, 2.25, "#dcfce7", "#16a34a", lw=1.4, r=0.5)
    ax.text(xc, 54.78, r"Final RMSNorm $\rightarrow$ Linear LM Head (Tied)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#14532d")
    _arrow(ax, (xc, 55.9), (xc, 56.9), ms=9.5)

    _box(ax, bx + 2.2, 56.9, bw - 4.4, 2.2, "#ccfbf1", "#0d9488", lw=1.4, r=0.5)
    ax.text(xc, 58.0, r"Softmax $\rightarrow$ Output Probabilities", ha="center", va="center", fontsize=8.9, fontweight="bold", color="#115e59")

    # Zoom connectors
    ax.plot([bx + bw, 50.2], [41.35, 61.5], color="#3b82f6", lw=1.05, ls=":", alpha=0.85, zorder=2)
    ax.plot([bx + bw, 50.2], [35.95, 26.8], color="#3b82f6", lw=1.05, ls=":", alpha=0.85, zorder=2)

    # Panel (b): Zoomed-in Fast-Slow Skip-MoE
    _box(ax, 50.2, 26.8, 48.6, 35.5, "#ffffff", "#93c5fd", lw=1.5, r=1.0, z=1)
    ax.text(51.5, 60.7, "(b) Zoomed-In: Fast-Slow Skip-MoE (Per-Pass Top-2 / 32-Slot Router)", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#1e3a8a")

    rx = 74.5
    ax.text(rx, 28.1, r"Normalized Token State   $\tilde{h} = \mathrm{Iter\text{-}RMSNorm}_p(h)$   $[B \cdot T,\ 384]$", ha="center", va="center", fontsize=8.8, color="#334155")
    _arrow(ax, (rx, 29.05), (rx, 30.4))

    _box(ax, rx - 21.4, 30.4, 42.8, 3.25, "#fef3c7", "#d97706", lw=1.45, r=0.55)
    ax.text(rx, 32.55, r"Pass-Specific Router  $W_r^{(p)}\ (384 \rightarrow 32)\ \rightarrow\ \mathrm{Softmax}\ \rightarrow\ \mathrm{Top\text{-}2}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#78350f")
    ax.text(rx, 31.15, "Switch load-balancing loss (0.01) across 32 slots maintains ~50/50 equilibrium (~0.99 real experts/pass)", ha="center", va="center", fontsize=7.45, color="#92400e")

    _arrow(ax, (rx - 8.0, 33.65), (62.5, 35.7), color="#059669", lw=1.5)
    _arrow(ax, (rx + 8.0, 33.65), (86.5, 35.7), color="#2563eb", lw=1.5)

    # Fast Bank
    _box(ax, 52.0, 35.7, 21.0, 7.6, "#ecfdf5", "#059669", lw=1.5, r=0.65)
    ax.text(62.5, 42.15, "Fast Path: System-1 Skip Bank", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065f46")
    ax.text(62.5, 40.75, r"16 Zero-Compute Skip Slots ($\varnothing$)", ha="center", va="center", fontsize=8.0, color="#047857")
    for idx, lbl in enumerate([r"$\varnothing_1$", r"$\varnothing_2$", r"$\varnothing_3$", r"$\cdots$", r"$\varnothing_{16}$"]):
        px = 53.0 + idx * 3.85
        _box(ax, px, 37.9, 3.45, 1.95, "#d1fae5", "#10b981", lw=1.0, r=0.35)
        ax.text(px + 1.725, 38.88, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.text(62.5, 36.7, r"0 Params $\cdot$ 0 FLOPs $\cdot$ Identity Bypass ($\Delta = 0$)", ha="center", va="center", fontsize=7.3, color="#047857")

    # Slow Bank
    _box(ax, 76.0, 35.7, 21.0, 7.6, "#eff6ff", "#2563eb", lw=1.5, r=0.65)
    ax.text(86.5, 42.15, "Slow Path: System-2 Expert Bank", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1e3a8a")
    ax.text(86.5, 40.75, r"16 Real SwiGLU Experts ($d_{\mathrm{ff}} = 768$)", ha="center", va="center", fontsize=8.0, color="#1d4ed8")
    for idx, lbl in enumerate([r"$E_1$", r"$E_2$", r"$E_3$", r"$\cdots$", r"$E_{16}$"]):
        px = 77.0 + idx * 3.85
        _box(ax, px, 37.9, 3.45, 1.95, "#bfdbfe", "#3b82f6", lw=1.0, r=0.35)
        ax.text(px + 1.725, 38.88, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax.text(86.5, 36.7, "Shared across Loop 1 & Loop 2 (32 Experts Total)", ha="center", va="center", fontsize=7.3, color="#1d4ed8")

    _arrow(ax, (59.0, 43.3), (59.0, 45.6), color="#16a34a", lw=1.4, ms=10.0)
    _arrow(ax, (68.5, 43.3), (72.5, 45.6), color="#ca8a04", lw=1.35, ms=9.5)
    _arrow(ax, (80.5, 43.3), (76.5, 45.6), color="#ca8a04", lw=1.35, ms=9.5)
    _arrow(ax, (90.0, 43.3), (90.0, 45.6), color="#2563eb", lw=1.4, ms=10.0)

    cards = [
        (51.8, "#dcfce7", "#16a34a", "#14532d", "0-Step Fast Skip", "30.5% tokens", r"$\mathrm{Top\text{-}2} = (\varnothing,\ \varnothing)$", "0 Matmuls · Pure Residual"),
        (67.2, "#fef9c3", "#ca8a04", "#713f12", "1-Step Light Refine", "40.2% tokens", r"$\mathrm{Top\text{-}2} = (E_i,\ \varnothing)$", r"1 Matmul · $w = \frac{p_E}{p_E + p_\varnothing}$"),
        (82.6, "#dbeafe", "#2563eb", "#1e3a8a", "2-Step Deep Fusion", "29.3% tokens", r"$\mathrm{Top\text{-}2} = (E_i,\ E_j)$", "2 Matmuls · Full Capacity"),
    ]
    for cx0, fc, ec, tc, t1, t2, t3, t4 in cards:
        cw = 14.6
        _box(ax, cx0, 45.6, cw, 7.6, fc, ec, lw=1.4, r=0.55)
        mid = cx0 + cw / 2.0
        ax.text(mid, 52.05, t1, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
        ax.text(mid, 50.3, t2, ha="center", va="center", fontsize=9.6, fontweight="bold", color=ec)
        ax.text(mid, 48.45, t3, ha="center", va="center", fontsize=7.9, color="#334155")
        ax.text(mid, 46.8, t4, ha="center", va="center", fontsize=7.1, color="#475569")
        _arrow(ax, (mid, 53.2), (mid, 55.0), color=ec, lw=1.35, ms=9.5)

    _box(ax, 53.1, 55.0, 42.8, 4.15, "#f1f5f9", "#475569", lw=1.45, r=0.55)
    ax.text(rx, 58.1, "Sparse Residual Output (Zero-Slot Matmuls Literally Skipped on GPU)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0f172a")
    ax.text(
        rx, 56.35,
        r"$h_{\mathrm{out}} = h + \alpha_{\mathrm{ffn},p} \sum_{k \in \mathrm{Real}} w_k \cdot \mathrm{SwiGLU}(\tilde{h})$     (Avg ~0.99 FFN Calls / Pass)",
        ha="center", va="center", fontsize=7.9, color="#334155",
    )

    # Panel (c): Unrolled 4-Pass Flow & Equal-FLOPs Dividend
    _box(ax, 50.2, 1.5, 48.6, 23.8, "#ffffff", "#cbd5e1", lw=1.1, r=1.0, z=1)
    ax.text(51.5, 23.8, "(c) Unrolled 4-Pass Execution Flow & 3-Seed Equal-FLOPs Scaling Results (12.97 PF)", ha="left", va="center", fontsize=10.3, fontweight="bold", color="#0f172a")

    stages = [
        (51.6, 6.2, "#ede9fe", "#7c3aed", "#4c1d95", "Prelude", "L0 Dense"),
        (59.4, 7.2, "#eff6ff", "#2563eb", "#1e3a8a", "Pass 0", "Phys 1 · 0.98s"),
        (67.8, 7.2, "#eff6ff", "#2563eb", "#1e3a8a", "Pass 1", "Phys 2 · 1.01s"),
        (76.8, 7.2, "#ecfeff", "#0284c7", "#075985", "Pass 2", "Phys 1 · 0.99s"),
        (85.2, 7.2, "#ecfeff", "#0284c7", "#075985", "Pass 3", "Phys 2 · 0.97s"),
        (93.6, 4.4, "#ede9fe", "#7c3aed", "#4c1d95", "Coda", "L5 + LM"),
    ]
    for sx, sw, fc, ec, tc, s1, s2 in stages:
        _box(ax, sx, 16.0, sw, 3.6, fc, ec, lw=1.35, r=0.45)
        ax.text(sx + sw / 2.0, 18.45, s1, ha="center", va="center", fontsize=8.3, fontweight="bold", color=tc)
        ax.text(sx + sw / 2.0, 17.0, s2, ha="center", va="center", fontsize=7.1, color="#334155")

    for i in range(len(stages) - 1):
        _arrow(ax, (stages[i][0] + stages[i][1], 17.8), (stages[i + 1][0], 17.8), lw=1.3, ms=9.0)

    ax.plot([59.6, 59.6, 74.8, 74.8], [20.1, 20.8, 20.8, 20.1], color="#2563eb", lw=1.2)
    ax.text(67.2, 21.55, "Loop 1 (Initial Pass)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1d4ed8")
    ax.plot([77.0, 77.0, 92.2, 92.2], [20.1, 20.8, 20.8, 20.1], color="#0284c7", lw=1.2)
    ax.text(84.6, 21.55, "Loop 2 (Weight-Reused Refinement)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0369a1")

    _arrow(ax, (63.0, 15.9), (80.4, 15.9), color="#64748b", lw=1.1, style="<->", rad=0.20, ls="--", ms=8.0)
    ax.text(71.7, 13.55, r"Shared Phys-1 & Phys-2 Weights  +  $x_{\mathrm{anchor}}$ Re-Injection", ha="center", va="center", fontsize=7.5, color="#475569")

    _box(ax, 51.6, 2.7, 22.3, 9.4, "#fff7ed", "#ea580c", lw=1.3, r=0.6)
    ax.text(62.75, 10.9, "Equal-FLOPs Skip-to-Scale Mechanism", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#9a3412")
    bullets_l = [
        r"$\bullet$ Zero-skip cuts FFN $2.00 \rightarrow 0.99$ steps/pass",
        r"$\bullet$ Saves ~18% total FLOPs per token",
        r"$\bullet$ Reinvests into +22.4% more tokens & steps",
        "   (122.4M tok / 3,738 steps at exact 12.97 PF)",
        r"$\bullet$ Whole-block 2$\times$ loop lifts multi-step logic",
    ]
    for idx, line in enumerate(bullets_l):
        ax.text(52.4, 9.2 - idx * 1.48, line, ha="left", va="center", fontsize=7.4, color="#431407")

    _box(ax, 75.1, 2.7, 22.3, 9.4, "#ecfdf5", "#059669", lw=1.3, r=0.6)
    ax.text(86.25, 10.9, "3-Seed Verified Wins (12 Architectures)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#065f46")
    bullets_r = [
        r"$\bullet$ Val Loss: $2.9916 \pm 0.0010$ (#1, -0.033 vs C1)",
        r"$\bullet$ Slow Exam: $79.6 \pm 3.0\%$ (#1, +5.5% vs C1)",
        r"$\bullet$ Multi-Step Arith: 70.5% (vs C1 54.0%, +16.5%)",
        r"$\bullet$ Peak VRAM: 6,401 MB (#1 lowest of all 12)",
        r"$\bullet$ RTX 5080 Prefill: 266.6k tok/s (3/3 seeds)",
    ]
    for idx, line in enumerate(bullets_r):
        ax.text(75.9, 9.2 - idx * 1.48, line, ha="left", va="center", fontsize=7.4, fontweight="bold" if idx < 2 else "normal", color="#064e3b")

    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"fig1_architecture.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


# =============================================================================
# FIGURE 2: 12-MODEL x 3-SEED EQUAL-FLOPS SCALING CURVES (100% ENGLISH)
# =============================================================================
def _load_trajs(stage_dir: Path, seeds: List[int], model: str):
    trajs = []
    for s in seeds:
        mp = stage_dir / f"seed_{s}" / model / "metrics.jsonl"
        pts = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if json.loads(l).get("type") == "eval"]
        trajs.append(pts)
    return trajs


def make_fig2_scaling_curves(stage_dir: Path, out_dir: Path) -> None:
    seeds = [42, 1337, 2026]
    models = [
        ("c1c2_loop_skip", "Fast-Slow Loop-MoE (C1+C2, 12.97 PF)", "#0284c7", 2.8, "-", 1.0),
        ("c2_moe_pp_eqflops", "MoE++ Skip-Only Eq-FLOPs (12.97 PF)", "#0f766e", 2.5, "--", 1.0),
        ("c1_block_loop", "Block-Loop MoE (C1, 100M / 12.97 PF)", "#2563eb", 2.4, "-", 0.95),
        ("c0_vanilla_moe", "Vanilla MoE (C0, 100M / 12.97 PF)", "#334155", 2.2, "-", 0.95),
        ("c2_moe_pp", "MoE++ Skip-Only (C2, 100M / 10.7 PF)", "#14b8a6", 1.6, ":", 0.85),
        ("c1_dyn_width", "C1 + Global Dyn-Width (D2, 12.97 PF)", "#22c55e", 1.4, "-", 0.72),
        ("e2_hetero_intra", "Hetero-Depth MoE (E2, 12.97 PF)", "#d97706", 1.4, "-", 0.72),
        ("c1e2_combo", "Block-Loop + Hetero (C1+E2, 12.97 PF)", "#f43f5e", 1.35, "-", 0.70),
        ("c1_block_early_exit", "C1 + Block Early-Exit (D1, 12.97 PF)", "#ea580c", 1.4, "-", 0.72),
        ("c1_2d_width_depth", "2D Width+Depth Loop (D3, 12.97 PF)", "#dc2626", 1.35, "-", 0.70),
        ("e3a_learnable_depth", "Learnable Depth Annealed (E3a, 11.3 PF)", "#a855f7", 1.35, "-.", 0.70),
        ("c1_dyn_width_perseq", "C1 + Per-Seq Width (D2-PerSeq, 12.97 PF)", "#15803d", 1.7, "-", 0.80),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
    panels = [
        ("avg_val_loss", "(a) Overall Validation Loss (4-Split Mean)", axes[0, 0]),
        ("val_zh", "(b) Val-Zh (Chinese FineWeb-Edu)", axes[0, 1]),
        ("val_en", "(c) Val-En (English FineWeb-Edu)", axes[0, 2]),
        ("val_math", "(d) Val-Math (FineMath-4plus)", axes[1, 0]),
        ("val_fastslow", "(e) Val-FastSlow (Bilingual Reasoning)", axes[1, 1]),
    ]

    for key, title, ax in panels:
        for m, lbl, col, lw, ls, alp in models:
            trajs = _load_trajs(stage_dir, seeds, m)
            min_len = min(len(t) for t in trajs)
            xs = np.mean([[t[i]["cum_flops"] / 1e15 for i in range(min_len)] for t in trajs], axis=0)
            ys_mat = [
                [t[i]["avg_val_loss"] if key == "avg_val_loss" else t[i]["splits"][key]["loss"] for i in range(min_len)]
                for t in trajs
            ]
            arr = np.asarray(ys_mat, dtype=np.float64)
            ym, ys = arr.mean(axis=0), arr.std(axis=0, ddof=1)
            ax.plot(xs, ym, label=lbl, color=col, linewidth=lw, linestyle=ls, alpha=alp, marker="o", markersize=2.8)
            ax.fill_between(xs, ym - ys, ym + ys, color=col, alpha=0.10 if alp < 0.9 else 0.14)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Cumulative Training FLOPs (PF)", fontsize=9.5)
        ax.set_ylabel("Validation NLL (nats, lower is better)", fontsize=9.2)
        ax.grid(True, alpha=0.28, linestyle="--")

    # Panel (f): Equal-FLOPs Gain vs C0
    ax_gap = axes[1, 2]
    c0_trajs = _load_trajs(stage_dir, seeds, "c0_vanilla_moe")
    for m, lbl, col, lw, ls, alp in models:
        if m == "c0_vanilla_moe":
            continue
        trajs = _load_trajs(stage_dir, seeds, m)
        min_len = min(len(t) for t in trajs)
        xs = np.mean([[t[i]["cum_flops"] / 1e15 for i in range(min_len)] for t in trajs], axis=0)
        deltas = []
        for s_idx in range(len(seeds)):
            c0_f = np.asarray([p["cum_flops"] / 1e15 for p in c0_trajs[s_idx]], dtype=np.float64)
            c0_l = np.asarray([p["avg_val_loss"] for p in c0_trajs[s_idx]], dtype=np.float64)
            m_f = np.asarray([trajs[s_idx][i]["cum_flops"] / 1e15 for i in range(min_len)], dtype=np.float64)
            m_l = np.asarray([trajs[s_idx][i]["avg_val_loss"] for i in range(min_len)], dtype=np.float64)
            deltas.append(m_l - np.interp(m_f, c0_f, c0_l))
        d_arr = np.asarray(deltas, dtype=np.float64)
        dm, ds = d_arr.mean(axis=0), d_arr.std(axis=0, ddof=1)
        ax_gap.plot(xs, dm, color=col, linewidth=lw, linestyle=ls, alpha=alp, marker="o", markersize=2.8)
        ax_gap.fill_between(xs, dm - ds, dm + ds, color=col, alpha=0.10 if alp < 0.9 else 0.14)

    ax_gap.axhline(0.0, color="#0f172a", linestyle=":", linewidth=1.3)
    ax_gap.annotate(
        "20M->30M\ncrossover", xy=(3.4, 0.015), xytext=(2.0, 0.095),
        fontsize=8.2, fontweight="bold", color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1),
    )
    ax_gap.annotate(
        "Fast-Slow Loop-MoE\n-0.0384 vs C0 (3/3 seeds)", xy=(12.97, -0.038), xytext=(7.2, -0.175),
        fontsize=8.2, fontweight="bold", color="#0369a1",
        arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.2),
    )
    ax_gap.set_title("(f) Equal-FLOPs Gain vs C0 Vanilla MoE (Lower = Better)", fontsize=10.4, fontweight="bold", color="#0f172a")
    ax_gap.set_xlabel("Cumulative Training FLOPs (PF)", fontsize=9.5)
    ax_gap.set_ylabel(r"$\Delta$ Val Loss vs C0 at Matched FLOPs (nats)", fontsize=9.1)
    ax_gap.grid(True, alpha=0.28, linestyle="--")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 1.005))
    fig.suptitle("Multi-Seed Equal-FLOPs Scaling Curves Across 12 Architectures (3 Seeds, RTX 5080)", fontsize=13.8, fontweight="bold", y=1.045)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_scaling_curves.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


# =============================================================================
# FIGURE 3: CLEAN NON-OVERLAPPING PARETO FRONTIER (100% ENGLISH)
# =============================================================================
def make_fig3_pareto(results_json: Path, out_dir: Path) -> None:
    data = json.loads(results_json.read_text(encoding="utf-8"))["models"]

    meta = {
        "c1c2_loop_skip":      ("Fast-Slow Loop-MoE", "#0284c7", (-118, -14), (-118,  8)),
        "c2_moe_pp_eqflops":   ("MoE++ Eq-FLOPs",     "#0f766e", (-108,  10), (  10, 12)),
        "c1_block_loop":       ("C1 Block-Loop",      "#2563eb", (-102, -10), (  10, -24)),
        "c0_vanilla_moe":      ("C0 Vanilla MoE",     "#334155", (-105,   8), (   8,  6)),
        "c2_moe_pp":           ("C2 MoE++ (100M)",    "#14b8a6", (  10,   4), (   8, -14)),
        "c1_dyn_width":        ("D2 Global Width",    "#22c55e", (-112,  -4), ( -92,  6)),
        "e2_hetero_intra":     ("E2 Hetero-Depth",    "#d97706", (-112,   9), ( -64, -22)),
        "c1e2_combo":          ("C1+E2 Combo",        "#f43f5e", (-95,    6), (  12, -2)),
        "c1_block_early_exit": ("D1 Block Early-Exit","#ea580c", (-122,   6), (  12, 10)),
        "c1_2d_width_depth":   ("D3 2D Width+Depth",  "#dc2626", (-118,   6), (  12, -16)),
        "e3a_learnable_depth": ("E3a Annealed Depth", "#a855f7", ( 10,    4), ( -98,  4)),
        "c1_dyn_width_perseq": ("D2-PerSeq Width",    "#15803d", (-112,  -2), (  12, -4)),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300)

    # Panel (a): Quality vs Compute Budget
    for key, (lbl, col, off1, off2) in meta.items():
        r = data[key]
        pf = r["cum_flops_PF_mean"]
        lm, ls = r["val_loss_mean"], r["val_loss_std"]
        ms = 10.5 if key in ("c1c2_loop_skip", "c2_moe_pp_eqflops", "c1_block_loop") else 7.5
        marker = "*" if key == "c1c2_loop_skip" else "o"
        ax1.errorbar(pf, lm, yerr=ls, fmt=marker, color=col, markersize=ms, capsize=3.5, elinewidth=1.4, zorder=5)
        ax1.annotate(
            lbl, (pf, lm), textcoords="offset points", xytext=off1,
            fontsize=8.3, fontweight="bold" if key in ("c1c2_loop_skip", "c2_moe_pp_eqflops", "c1_block_loop", "c0_vanilla_moe") else "normal",
            color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
        )

    # Pareto frontier line on ax1: C2 (100M) -> Fast-Slow Loop-MoE
    p1_x = [data["c2_moe_pp"]["cum_flops_PF_mean"], data["c1c2_loop_skip"]["cum_flops_PF_mean"]]
    p1_y = [data["c2_moe_pp"]["val_loss_mean"], data["c1c2_loop_skip"]["val_loss_mean"]]
    ax1.plot(p1_x, p1_y, color="#0284c7", linestyle="--", linewidth=1.4, alpha=0.55, zorder=2, label="Compute-Quality Pareto Frontier")
    ax1.set_xlim(10.5, 13.25)
    ax1.set_ylim(2.972, 3.172)
    ax1.set_title("(a) Validation Loss vs Compute Budget (Lower Left = Better)", fontsize=10.8, fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Cumulative Training FLOPs (PF)", fontsize=9.8)
    ax1.set_ylabel("Final 4-Split Validation Loss (nats)", fontsize=9.8)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax1.grid(True, alpha=0.28, linestyle="--")

    # Panel (b): Slow Reasoning Accuracy vs Measured RTX 5080 Prefill Throughput
    for key, (lbl, col, off1, off2) in meta.items():
        r = data[key]
        tps = r["prefill_k_tok_s"]
        sm, ss = r["slow_acc_mean"], r["slow_acc_std"]
        ms = 11.0 if key in ("c1c2_loop_skip", "c2_moe_pp_eqflops") else 7.5
        marker = "*" if key == "c1c2_loop_skip" else "s"
        ax2.errorbar(tps, sm, yerr=ss, fmt=marker, color=col, markersize=ms, capsize=3.5, elinewidth=1.4, zorder=5)
        ax2.annotate(
            lbl, (tps, sm), textcoords="offset points", xytext=off2,
            fontsize=8.3, fontweight="bold" if key in ("c1c2_loop_skip", "c2_moe_pp_eqflops", "c1_block_loop", "c0_vanilla_moe") else "normal",
            color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
        )

    # Upper-right Pareto frontier on ax2: Fast-Slow Loop-MoE -> MoE++ Eq-FLOPs -> Vanilla MoE
    p2_keys = ["c1c2_loop_skip", "c2_moe_pp_eqflops", "c0_vanilla_moe"]
    ax2.plot(
        [data[k]["prefill_k_tok_s"] for k in p2_keys],
        [data[k]["slow_acc_mean"] for k in p2_keys],
        color="#0284c7", linestyle="--", linewidth=1.4, alpha=0.55, zorder=2, label="Speed-Reasoning Pareto Frontier",
    )
    ax2.set_xlim(105, 395)
    ax2.set_ylim(63.0, 84.5)
    ax2.set_title("(b) Slow Reasoning Accuracy vs Inference Speed (Upper Right = Better)", fontsize=10.8, fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Measured RTX 5080 Prefill Throughput (k tok/s)", fontsize=9.8)
    ax2.set_ylabel("Slow Multi-Step Exam Accuracy (%)", fontsize=9.8)
    ax2.legend(loc="lower left", fontsize=8.3, frameon=True)
    ax2.grid(True, alpha=0.28, linestyle="--")

    fig.suptitle("Quality-Compute and Reasoning-Speed Pareto Frontiers (3-Seed Mean ± Std)", fontsize=13.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_pareto_tradeoff.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


# =============================================================================
# FIGURE 4: 3-PANEL MECHANISTIC AUTOPSY (100% ENGLISH)
# =============================================================================
def make_fig4_mechanistic(results_json: Path, out_dir: Path) -> None:
    data = json.loads(results_json.read_text(encoding="utf-8"))["models"]
    c0_26 = data["c0_vanilla_moe"]["loss_2_6PF_mean"]
    c0_fin = data["c0_vanilla_moe"]["val_loss_mean"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)

    # --- Panel (a): 2.6 PF (Under-trained ~20M) vs 12.97 PF (Full Scale) Delta vs C0 ---
    m_a = [
        ("c1c2_loop_skip", "Fast-Slow"),
        ("c2_moe_pp_eqflops", "MoE++ EqF"),
        ("c1_block_loop", "C1 Loop"),
        ("c1_dyn_width", "D2 Width"),
        ("e2_hetero_intra", "E2 Hetero"),
        ("c1e2_combo", "C1+E2"),
        ("c1_block_early_exit", "D1 Exit"),
        ("c1_2d_width_depth", "D3 2D"),
        ("c1_dyn_width_perseq", "D2-PerSeq"),
    ]
    x = np.arange(len(m_a))
    w = 0.36
    d_early = [data[k]["loss_2_6PF_mean"] - c0_26 for k, _ in m_a]
    d_final = [data[k]["val_loss_mean"] - c0_fin for k, _ in m_a]

    ax1.bar(x - w / 2, d_early, width=w, color="#93c5fd", edgecolor="#2563eb", lw=0.9, label="Early (2.6 PF / ~20M tok)")
    bar_cols = ["#0284c7" if v < 0 else "#dc2626" for v in d_final]
    ax1.bar(x + w / 2, d_final, width=w, color=bar_cols, edgecolor="#0f172a", lw=0.9, label="Final (12.97 PF, Blue=Win / Red=Lose)")
    ax1.axhline(0.0, color="#0f172a", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in m_a], fontsize=8.4, rotation=28, ha="right")
    ax1.set_ylabel(r"$\Delta$ Val Loss vs C0 Vanilla MoE (nats)", fontsize=9.2)
    ax1.set_title("(a) Scaling Crossover: 2.6 PF vs 12.97 PF", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax1.legend(loc="lower right", fontsize=7.7, frameon=True)
    ax1.grid(True, axis="y", alpha=0.28, linestyle="--")

    # --- Panel (b): Within-Domain Difficulty-Compute Correlation (3-Seed Spearman rho) ---
    m_b = [
        ("c1_block_early_exit", "D1 Early-Exit"),
        ("c1_2d_width_depth", "D3 2D W+D"),
        ("c1c2_loop_skip", "Fast-Slow\nLoop-MoE"),
        ("c2_moe_pp_eqflops", "MoE++\nEq-FLOPs"),
        ("e2_hetero_intra", "E2 Hetero"),
        ("c1_dyn_width", "D2 Global"),
        ("c1_dyn_width_perseq", "D2-PerSeq"),
    ]
    xb = np.arange(len(m_b))
    wb = 0.25
    r_zh = [data[k]["spearman_zh"] for k, _ in m_b]
    r_en = [data[k]["spearman_en"] for k, _ in m_b]
    r_ma = [data[k]["spearman_math"] for k, _ in m_b]

    ax2.bar(xb - wb, r_zh, width=wb, color="#2563eb", label="Val-Zh")
    ax2.bar(xb,      r_en, width=wb, color="#0d9488", label="Val-En")
    ax2.bar(xb + wb, r_ma, width=wb, color="#d97706", label="Val-Math")
    ax2.axhline(0.0, color="#0f172a", lw=1.1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in m_b], fontsize=7.8, rotation=16, ha="right")
    ax2.set_ylabel(r"Within-Domain Spearman $\rho$ (Compute vs Surprisal)", fontsize=9.0)
    ax2.set_title("(b) True System 1/2 Emerges Only in D1", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.grid(True, axis="y", alpha=0.28, linestyle="--")

    # --- Panel (c): Executed FFN Step Distribution Autopsy ---
    steps = ["0", "1", "2", "3", "4", "5", "6"]
    xc_idx = np.arange(len(steps))
    wc = 0.26
    h_fs = [data["c1c2_loop_skip"]["step_hist_pct"].get(s, 0.0) for s in steps]
    h_d2 = [data["c1_dyn_width"]["step_hist_pct"].get(s, 0.0) for s in steps]
    h_ps = [data["c1_dyn_width_perseq"]["step_hist_pct"].get(s, 0.0) for s in steps]

    ax3.bar(xc_idx - wc, h_fs, width=wc, color="#0284c7", label="Fast-Slow Loop-MoE (Healthy Skip)")
    ax3.bar(xc_idx,      h_d2, width=wc, color="#86efac", edgecolor="#16a34a", lw=0.7, label="D2 Global Width (Domain Hoarding)")
    ax3.bar(xc_idx + wc, h_ps, width=wc, color="#dc2626", label="D2-PerSeq (Bimodal Collapse)")
    ax3.annotate(
        "63.1% starved\nat 0 experts!", xy=(0 + wc, 63.1), xytext=(1.55, 56.0),
        fontsize=8.0, fontweight="bold", color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1),
    )
    ax3.annotate(
        "30.4% crammed\nat max-6!", xy=(6 + wc, 30.4), xytext=(3.8, 37.5),
        fontsize=8.0, fontweight="bold", color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1),
    )
    ax3.set_xticks(xc_idx)
    ax3.set_xticklabels([f"{s}" for s in steps], fontsize=9.0)
    ax3.set_xlabel("Executed Real Experts per Token per Pass", fontsize=9.3)
    ax3.set_ylabel("Token Share (%)", fontsize=9.3)
    ax3.set_ylim(0, 72)
    ax3.set_title("(c) Per-Pass Step Histogram & Bimodal Collapse", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax3.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax3.grid(True, axis="y", alpha=0.28, linestyle="--")

    fig.suptitle("Mechanistic Diagnostics Across 36 Multi-Seed Runs: Why Skip-to-Scale Beats Reallocation", fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_mechanistic_diagnostics.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    configure_pub_style()
    repo_root = Path(__file__).resolve().parent.parent
    fig_dir = repo_root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = repo_root / "runs" / "stage1_100m"
    res_json = repo_root / "results" / "stage1_12model_3seed.json"

    make_fig0_teaser(res_json, fig_dir)
    make_fig1_architecture(fig_dir)
    make_fig2_scaling_curves(stage_dir, fig_dir)
    make_fig3_pareto(res_json, fig_dir)
    make_fig4_mechanistic(res_json, fig_dir)
    print(f"All 5 camera-ready English figures saved to {fig_dir}")
