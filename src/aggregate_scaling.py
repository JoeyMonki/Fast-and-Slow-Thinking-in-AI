"""
Aggregate multi-seed Stage 1 (100M tokens) scaling results across runs/stage1_100m/seed_*/,
compute Mean +/- Std tables, trajectory gap (10M -> 100M tokens), and generate publication-ready
Matplotlib PNG figures:
  1. scaling_curves.png : Validation Loss vs Cumulative FLOPs (Overall + Zh/En/Math/FastSlow) with +/- 1 std bands
  2. pareto_tradeoff.png: Val Loss & Slow Reasoning Accuracy vs Cumulative FLOPs and Real RTX 5080 Throughput
  3. scaling_summary.md : Complete multi-seed Mean +/- Std Markdown report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = [
    "c0_vanilla_moe",
    "c1_block_loop",
    "c2_moe_pp",
    "c2_moe_pp_eqflops",
    "c1c2_loop_skip",
    "c1_dyn_width_perseq",
    "c1_dyn_width",
    "e2_hetero_intra",
    "c1e2_combo",
    "c1_block_early_exit",
    "c1_2d_width_depth",
    "e3a_learnable_depth",
]

MODEL_LABELS = {
    "c0_vanilla_moe": "C0: Vanilla MoE (2.0x, 100M)",
    "c1_block_loop": "C1: Block-Loop MoE (Q1, 2.0x)",
    "c2_moe_pp": "C2: MoE++ Skip-Only (100M, 10.7PF)",
    "c2_moe_pp_eqflops": "D1A: C2 MoE++ Eq-FLOPs (12.97PF)",
    "c1c2_loop_skip": "D1B: C1+C2 Loop-Skip Eq-FLOPs (12.97PF)",
    "c1_dyn_width_perseq": "D2-PerSeq: C1 Per-Seq Width 0..6 (12.97PF)",
    "c1_dyn_width": "D2: C1 Global Dyn-Width (12.97PF)",
    "e2_hetero_intra": "E2: Hetero-Depth MoE (Q2, 12.97PF)",
    "c1e2_combo": "C1+E2: Combo Loop+Hetero (12.97PF)",
    "c1_block_early_exit": "D1: C1 Block Early-Exit 1/2/4 (12.97PF)",
    "c1_2d_width_depth": "D3: 2D Width+Depth Loop MoE (12.97PF)",
    "e3a_learnable_depth": "E3a: Warmup->Internalize (11.3PF)",
}

MODEL_COLORS = {
    "c0_vanilla_moe": "#64748b",
    "c1_block_loop": "#2563eb",
    "c2_moe_pp": "#14b8a6",
    "c2_moe_pp_eqflops": "#0f766e",
    "c1c2_loop_skip": "#0284c7",
    "c1_dyn_width_perseq": "#15803d",
    "c1_dyn_width": "#86efac",
    "e2_hetero_intra": "#d97706",
    "c1e2_combo": "#f43f5e",
    "c1_block_early_exit": "#ea580c",
    "c1_2d_width_depth": "#dc2626",
    "e3a_learnable_depth": "#a855f7",
}


def _fmt_ms(vals: List[float], fmt: str = ".4f", scale: float = 1.0) -> str:
    if not vals:
        return "-"
    arr = np.asarray(vals, dtype=np.float64) * scale
    if len(arr) == 1:
        return f"{arr[0]:{fmt}}"
    return f"{arr.mean():{fmt}} ± {arr.std(ddof=1):{fmt}}"


def _load_eval_trajectories(seed_dirs: List[Path], model_name: str) -> List[List[Dict]]:
    trajs = []
    for sd in seed_dirs:
        mp = sd / model_name / "metrics.jsonl"
        if not mp.exists():
            continue
        pts = []
        with open(mp, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("type") == "eval":
                    pts.append(rec)
        if pts:
            trajs.append(pts)
    return trajs


def plot_scaling_curves(seed_dirs: List[Path], models: List[str], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=160)
    panels = [
        ("avg_val_loss", "Overall Validation Loss (4-Split Mean)", axes[0, 0]),
        ("val_zh", "Val-Zh (Chinese Fineweb-Edu)", axes[0, 1]),
        ("val_en", "Val-En (English FineWeb-Edu)", axes[0, 2]),
        ("val_math", "Val-Math (FineMath-4plus)", axes[1, 0]),
        ("val_fastslow", "Val-FastSlow (Bilingual Reasoning)", axes[1, 1]),
    ]

    for key, title, ax in panels:
        for m in models:
            trajs = _load_eval_trajectories(seed_dirs, m)
            if not trajs:
                continue
            min_len = min(len(t) for t in trajs)
            xs = np.mean([[t[i]["cum_flops"] / 1e15 for i in range(min_len)] for t in trajs], axis=0)
            ys_mat = []
            for t in trajs:
                if key == "avg_val_loss":
                    ys_mat.append([t[i]["avg_val_loss"] for i in range(min_len)])
                else:
                    ys_mat.append([t[i]["splits"][key]["loss"] for i in range(min_len)])
            ys_arr = np.asarray(ys_mat, dtype=np.float64)
            y_mean = ys_arr.mean(axis=0)
            y_std = ys_arr.std(axis=0, ddof=1) if len(ys_arr) > 1 else np.zeros_like(y_mean)
            color = MODEL_COLORS.get(m, "#111827")
            lw = 2.8 if m in ("c1_block_loop", "c1c2_loop_skip", "c2_moe_pp_eqflops", "c1_dyn_width_perseq") else 1.5
            ls = "--" if m in ("c2_moe_pp", "c2_moe_pp_eqflops", "e3a_learnable_depth") else "-"
            alpha_l = 1.0 if m in ("c0_vanilla_moe", "c1_block_loop", "c1c2_loop_skip", "c2_moe_pp_eqflops", "c1_dyn_width_perseq") else 0.72
            ax.plot(xs, y_mean, label=MODEL_LABELS.get(m, m), color=color, linewidth=lw, linestyle=ls, alpha=alpha_l, marker="o", markersize=3.2)
            if len(ys_arr) > 1:
                ax.fill_between(xs, y_mean - y_std, y_mean + y_std, color=color, alpha=0.12)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cumulative Training FLOPs (PF)")
        ax.set_ylabel("Validation NLL (nats, lower is better)")
        ax.grid(True, alpha=0.3)

    # Panel 6: Strict Equal-FLOPs Scaling advantage vs C0 Vanilla MoE (interpolated at exact matched PF!)
    ax_gap = axes[1, 2]
    c0_trajs = _load_eval_trajectories(seed_dirs, "c0_vanilla_moe")
    if c0_trajs:
        for m in models:
            if m == "c0_vanilla_moe":
                continue
            trajs = _load_eval_trajectories(seed_dirs, m)
            if not trajs:
                continue
            n_pair = min(len(c0_trajs), len(trajs))
            min_len = min(len(t) for t in trajs[:n_pair])
            flops_grid = np.mean([[trajs[s][i]["cum_flops"] / 1e15 for i in range(min_len)] for s in range(n_pair)], axis=0)
            deltas_list = []
            for s in range(n_pair):
                c0_f = np.asarray([pt["cum_flops"] / 1e15 for pt in c0_trajs[s]], dtype=np.float64)
                c0_l = np.asarray([pt["avg_val_loss"] for pt in c0_trajs[s]], dtype=np.float64)
                m_f = np.asarray([trajs[s][i]["cum_flops"] / 1e15 for i in range(min_len)], dtype=np.float64)
                m_l = np.asarray([trajs[s][i]["avg_val_loss"] for i in range(min_len)], dtype=np.float64)
                c0_interp = np.interp(m_f, c0_f, c0_l)
                deltas_list.append(m_l - c0_interp)
            deltas = np.asarray(deltas_list, dtype=np.float64)
            dm = deltas.mean(axis=0)
            ds = deltas.std(axis=0, ddof=1) if n_pair > 1 else np.zeros_like(dm)
            color = MODEL_COLORS.get(m, "#111827")
            lw = 2.6 if m in ("c1_block_loop", "c1c2_loop_skip", "c2_moe_pp_eqflops", "c1_dyn_width_perseq") else 1.4
            ls = "--" if m in ("c2_moe_pp", "c2_moe_pp_eqflops", "e3a_learnable_depth") else "-"
            ax_gap.plot(flops_grid, dm, label=MODEL_LABELS.get(m, m), color=color, linewidth=lw, linestyle=ls, marker="o", markersize=3.2)
            if n_pair > 1:
                ax_gap.fill_between(flops_grid, dm - ds, dm + ds, color=color, alpha=0.12)
        ax_gap.axhline(0.0, color="#0f172a", linestyle=":", linewidth=1.2)
        ax_gap.set_title("Equal-FLOPs Gain vs C0 Vanilla MoE (More Negative = Better)", fontsize=10.5, fontweight="bold")
        ax_gap.set_xlabel("Cumulative Training FLOPs (PF)")
        ax_gap.set_ylabel("Δ Val Loss vs C0 at Same FLOPs (nats)")
        ax_gap.grid(True, alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Spectrum-Loop MoE: 12-Model Multi-Seed Equal-FLOPs Scaling Curves (RTX 5080)", fontsize=14, fontweight="bold", y=1.055)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_pareto(agg: Dict[str, Dict[str, List[float]]], models: List[str], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    for m in models:
        if m not in agg or not agg[m]["loss"]:
            continue
        color = MODEL_COLORS.get(m, "#111827")
        lbl = MODEL_LABELS.get(m, m)
        pf = np.mean(agg[m]["cum_flops_PF"])
        loss_m, loss_s = np.mean(agg[m]["loss"]), (np.std(agg[m]["loss"], ddof=1) if len(agg[m]["loss"]) > 1 else 0.0)
        slow_m, slow_s = np.mean(agg[m]["slow_acc"]) * 100, (np.std(agg[m]["slow_acc"], ddof=1) * 100 if len(agg[m]["slow_acc"]) > 1 else 0.0)
        tps = np.mean(agg[m]["prefill_tok_s"]) / 1e3

        ax1.errorbar(pf, loss_m, yerr=loss_s, fmt="o", color=color, markersize=9, capsize=4, label=lbl)
        ax1.annotate(m, (pf, loss_m), textcoords="offset points", xytext=(6, 4), fontsize=8.5, color=color, fontweight="bold")

        ax2.errorbar(tps, slow_m, yerr=slow_s, fmt="s", color=color, markersize=9, capsize=4, label=lbl)
        ax2.annotate(m, (tps, slow_m), textcoords="offset points", xytext=(6, 4), fontsize=8.5, color=color, fontweight="bold")

    ax1.set_title("Quality vs Compute Budget (Lower Left = Better)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Cumulative Training FLOPs (PF)")
    ax1.set_ylabel("Final 4-Split Val Loss (nats)")
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Slow Reasoning Accuracy vs Real Inference Speed (Upper Right = Better)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Measured RTX 5080 Prefill Throughput (k tok/s)")
    ax2.set_ylabel("Slow Multi-Step Exam Accuracy (%)")
    ax2.grid(True, alpha=0.3)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def aggregate_root(root_dir: Path) -> None:
    seed_dirs = sorted([p for p in root_dir.glob("seed_*") if p.is_dir() and (p / "report.json").exists()])
    if not seed_dirs:
        print(f"No completed seed reports found in {root_dir}")
        return

    per_seed_reports = {}
    for sd in seed_dirs:
        with open(sd / "report.json", "r", encoding="utf-8") as f:
            per_seed_reports[sd.name] = json.load(f)

    models_present = [m for m in MODEL_ORDER if any(m in r for r in per_seed_reports.values())]
    for r in per_seed_reports.values():
        for m in r:
            if m not in models_present:
                models_present.append(m)

    agg: Dict[str, Dict[str, List[float]]] = {}
    e3a_frozen_all: Dict[str, object] = {}
    for m in models_present:
        bucket: Dict[str, List[float]] = {
            k: [] for k in [
                "params_M", "cum_flops_PF", "mean_depth", "loss", "val_zh", "val_en",
                "val_math", "val_fastslow", "loss_easy50", "loss_hard20",
                "fast_acc", "slow_acc", "chain_hop", "state_trace", "arith_multi",
                "train_tok_s", "prefill_tok_s", "peak_vram_mb",
            ]
        }
        for sname, rep in per_seed_reports.items():
            if m not in rep:
                continue
            d = rep[m]
            ov = d["overall"]
            sp = d["splits"]
            ex = d["exam"]
            bt = ex.get("by_task", {})
            gb = d.get("gpu_bench", {})
            bucket["params_M"].append(d["params_M"])
            bucket["cum_flops_PF"].append(d["cum_flops_PF"])
            bucket["mean_depth"].append(ov["mean_depth"])
            bucket["loss"].append(ov["loss"])
            bucket["val_zh"].append(sp["val_zh"]["loss"])
            bucket["val_en"].append(sp["val_en"]["loss"])
            bucket["val_math"].append(sp["val_math"]["loss"])
            bucket["val_fastslow"].append(sp["val_fastslow"]["loss"])
            bucket["loss_easy50"].append(ov["loss_easy50"])
            bucket["loss_hard20"].append(ov["loss_hard20"])
            bucket["fast_acc"].append(ex["fast"]["acc"])
            bucket["slow_acc"].append(ex["slow"]["acc"])
            bucket["chain_hop"].append(bt.get("slow/chain_hop", 0.0))
            bucket["state_trace"].append(bt.get("slow/state_trace", 0.0))
            bucket["arith_multi"].append(bt.get("slow/arith_multi", 0.0))
            bucket["train_tok_s"].append(d["train_tok_s"])
            bucket["prefill_tok_s"].append(gb.get("prefill_B16_T512_tok_s", 0.0))
            bucket["peak_vram_mb"].append(d["peak_vram_mb"])
            if d.get("frozen_e3a_depths") is not None:
                e3a_frozen_all[sname] = d["frozen_e3a_depths"]
        agg[m] = bucket

    plot_scaling_curves(seed_dirs, models_present, root_dir / "scaling_curves.png")
    plot_pareto(agg, models_present, root_dir / "pareto_tradeoff.png")

    seed_names = [sd.name for sd in seed_dirs]
    lines = [
        "# Fast-Slow Loop-MoE Stage 1 Multi-Seed Scaling Report (12.97 PF Compute Budget)",
        "",
        f"> Completed seeds: {', '.join(seed_names)} ({len(seed_names)} seeds total)",
        "",
        "## 1. Dimension 1: Matched-Budget Language Modeling (Mean +/- Std, Lower is Better)",
        "",
        "| Model | Seeds | FLOPs (PF) | Avg Depth | Val Loss (down) | Delta vs C0 | Val-Zh | Val-En | Val-Math | Val-FastSlow | Hard20 Loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    c0_mean = float(np.mean(agg["c0_vanilla_moe"]["loss"])) if "c0_vanilla_moe" in agg and agg["c0_vanilla_moe"]["loss"] else None
    for m in models_present:
        b = agg[m]
        n_s = len(b["loss"])
        delta_str = f"{(float(np.mean(b['loss'])) - c0_mean):+.4f}" if (c0_mean is not None and n_s > 0) else "-"
        lines.append(
            f"| `{m}` | {n_s} | {_fmt_ms(b['cum_flops_PF'], '.2f')} | {_fmt_ms(b['mean_depth'], '.2f')} | "
            f"**{_fmt_ms(b['loss'])}** | **{delta_str}** | {_fmt_ms(b['val_zh'])} | {_fmt_ms(b['val_en'])} | "
            f"{_fmt_ms(b['val_math'])} | {_fmt_ms(b['val_fastslow'])} | **{_fmt_ms(b['loss_hard20'])}** |"
        )

    lines += [
        "",
        "## 2. Dimensions 2 & 4: Fast/Slow Exam Accuracy (Mean +/- Std, Higher is Better) & RTX 5080 Speed",
        "",
        "| Model | Fast Acc | Slow Acc | Chain-Hop | State-Trace | Multi-Arith | Train (k tok/s) | Prefill (k tok/s) | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models_present:
        b = agg[m]
        lines.append(
            f"| `{m}` | {_fmt_ms(b['fast_acc'], '.1f', 100)}% | **{_fmt_ms(b['slow_acc'], '.1f', 100)}%** | "
            f"{_fmt_ms(b['chain_hop'], '.1f', 100)}% | {_fmt_ms(b['state_trace'], '.1f', 100)}% | "
            f"{_fmt_ms(b['arith_multi'], '.1f', 100)}% | {_fmt_ms(b['train_tok_s'], '.1f', 1e-3)} | "
            f"{_fmt_ms(b['prefill_tok_s'], '.1f', 1e-3)} | {_fmt_ms(b['peak_vram_mb'], '.0f')} |"
        )

    # Scaling trajectory checkpoint table (Equal-FLOPs 2.6PF vs 6.5PF vs Final PF)
    lines += [
        "",
        "## 3. Equal-FLOPs Scaling Trajectory (2.6 PF -> 6.5 PF -> Final Budget)",
        "",
        "| Model | 2.6 PF Loss | 6.5 PF Loss | Final Loss (PF / M tok) | 2.6PF -> Final Drop |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in models_present:
        trajs = _load_eval_trajectories(seed_dirs, m)
        if not trajs:
            continue
        def _at_pf(target_pf: float) -> List[float]:
            out_v = []
            for t in trajs:
                xs = np.asarray([r["cum_flops"] / 1e15 for r in t], dtype=np.float64)
                ys = np.asarray([r["avg_val_loss"] for r in t], dtype=np.float64)
                out_v.append(float(np.interp(target_pf, xs, ys)))
            return out_v
        v26, v65 = _at_pf(2.6), _at_pf(6.5)
        vfin = [t[-1]["avg_val_loss"] for t in trajs]
        pf_fin = float(np.mean([t[-1]["cum_flops"] / 1e15 for t in trajs]))
        tok_fin = float(np.mean([t[-1]["tokens_seen"] / 1e6 for t in trajs]))
        drop = float(np.mean(v26)) - float(np.mean(vfin))
        lines.append(
            f"| `{m}` | {_fmt_ms(v26)} | {_fmt_ms(v65)} | **{_fmt_ms(vfin)}** ({pf_fin:.2f}PF / {tok_fin:.1f}M) | -{drop:.4f} |"
        )

    if e3a_frozen_all:
        lines += ["", "## 4. E3a Frozen Learned Depths per Seed", ""]
        for sn, fd in e3a_frozen_all.items():
            lines.append(f"- `{sn}`: `{fd}`")

    lines += [
        "",
        "## 5. Figures",
        f"- Scaling curves (Mean +/- 1 std bands): `{root_dir / 'scaling_curves.png'}`",
        f"- Quality-compute & speed-accuracy Pareto frontier: `{root_dir / 'pareto_tradeoff.png'}`",
    ]

    out_md = root_dir / "scaling_summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    with open(root_dir / "scaling_summary.json", "w", encoding="utf-8") as f:
        json.dump({"seeds": seed_names, "agg": agg, "e3a_frozen": e3a_frozen_all}, f, indent=2, ensure_ascii=False)
    print(f"\n=== Multi-seed Scaling Summary saved to {out_md} ===")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root_dir", type=str, required=True)
    args = p.parse_args()
    aggregate_root(Path(args.root_dir))


if __name__ == "__main__":
    main()
