"""
Reproducible exporter for all paper tables and structured results (100% English).

Reads raw experiment outputs from:
  - runs/stage1_100m/seed_{42,1337,2026}/report.json and metrics.jsonl
  - runs/phase1_24m/phase2_full_report.json

Writes clean machine-readable and human-readable artifacts to results/:
  - results/stage1_12model_3seed.csv
  - results/stage1_12model_3seed.json
  - results/stage1_12model_3seed.md
  - results/phase1_24m_exploration.csv
  - results/phase1_24m_exploration.md
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


STAGE1_ORDER = [
    ("c1c2_loop_skip", "Fast-Slow Loop-MoE (C1+C2)"),
    ("c2_moe_pp_eqflops", "MoE++ Skip-Only (Eq-FLOPs)"),
    ("c1_block_loop", "Block-Loop MoE (C1)"),
    ("c0_vanilla_moe", "Vanilla MoE (C0)"),
    ("c1_dyn_width", "C1 + Global Dyn-Width (D2)"),
    ("e2_hetero_intra", "Hetero-Depth MoE (E2)"),
    ("c1e2_combo", "Block-Loop + Hetero-Depth (C1+E2)"),
    ("c2_moe_pp", "MoE++ Skip-Only (100M tok)"),
    ("c1_block_early_exit", "C1 + Block Early-Exit 1/2/4 (D1)"),
    ("c1_2d_width_depth", "2D Width+Depth Loop MoE (D3)"),
    ("e3a_learnable_depth", "Learnable Depth Annealed (E3a)"),
    ("c1_dyn_width_perseq", "C1 + Per-Seq Dyn-Width (D2-PerSeq)"),
]

PHASE1_ORDER = [
    ("c1_block_loop", "Block-Loop MoE (C1)"),
    ("e3a_learnable_depth", "Learnable Depth Annealed (E3a)"),
    ("c1e2_combo", "Block-Loop + Hetero-Depth (C1+E2)"),
    ("e2_hetero_intra", "Hetero-Depth MoE (E2)"),
    ("e4_act_inter_v2", "Free-ACT Inter-Expert v2 (max=8, 0-skip)"),
    ("c2_moe_pp", "MoE++ Skip-Only (C2)"),
    ("e4_act_intra_auto", "Free-ACT Intra-Expert (auto-lambda)"),
    ("e4_act_inter_auto", "Free-ACT Inter-Expert (auto-lambda)"),
    ("e4_act_intra_free", "Free-ACT Intra-Expert (fixed-lambda)"),
    ("c0_vanilla_moe", "Vanilla MoE (C0)"),
    ("e3b_dynamic_intra", "Progressive Early-Exit Intra (E3b-Intra)"),
    ("c0_scaled_05", "Vanilla MoE Resid-Scale 0.5 (LoopTitan Control)"),
    ("e3b_dynamic_inter", "Progressive Early-Exit Inter (E3b-Inter)"),
    ("e2_hetero_rand", "Random-Depth Falsification Control (E2-Rand)"),
]


def _ms(vals: List[float], fmt: str = ".4f", scale: float = 1.0) -> str:
    arr = np.asarray(vals, dtype=np.float64) * scale
    if len(arr) == 1:
        return f"{arr[0]:{fmt}}"
    return f"{arr.mean():{fmt}} +/- {arr.std(ddof=1):{fmt}}"


def export_stage1(root: Path, out_dir: Path) -> None:
    stage_dir = root / "runs" / "stage1_100m"
    seeds = [42, 1337, 2026]
    per_seed = {
        s: json.loads((stage_dir / f"seed_{s}" / "report.json").read_text(encoding="utf-8"))
        for s in seeds
    }

    rows = []
    json_out: Dict[str, object] = {"seeds": seeds, "models": {}}

    c0_mean_loss = float(np.mean([per_seed[s]["c0_vanilla_moe"]["overall"]["loss"] for s in seeds]))
    c1_mean_loss = float(np.mean([per_seed[s]["c1_block_loop"]["overall"]["loss"] for s in seeds]))

    for key, label in STAGE1_ORDER:
        v_loss = [per_seed[s][key]["overall"]["loss"] for s in seeds]
        v_zh = [per_seed[s][key]["splits"]["val_zh"]["loss"] for s in seeds]
        v_en = [per_seed[s][key]["splits"]["val_en"]["loss"] for s in seeds]
        v_math = [per_seed[s][key]["splits"]["val_math"]["loss"] for s in seeds]
        v_fs = [per_seed[s][key]["splits"]["val_fastslow"]["loss"] for s in seeds]
        v_e50 = [per_seed[s][key]["overall"]["loss_easy50"] for s in seeds]
        v_m30 = [per_seed[s][key]["overall"]["loss_mid30"] for s in seeds]
        v_h20 = [per_seed[s][key]["overall"]["loss_hard20"] for s in seeds]
        d_mean = [per_seed[s][key]["overall"]["mean_depth"] for s in seeds]
        d_e50 = [per_seed[s][key]["overall"]["depth_easy50"] for s in seeds]
        d_h20 = [per_seed[s][key]["overall"]["depth_hard20"] for s in seeds]
        rho_ov = [per_seed[s][key]["overall"]["spearman_rho"] for s in seeds]
        rho_zh = [per_seed[s][key]["splits"]["val_zh"]["spearman_rho"] for s in seeds]
        rho_en = [per_seed[s][key]["splits"]["val_en"]["spearman_rho"] for s in seeds]
        rho_math = [per_seed[s][key]["splits"]["val_math"]["spearman_rho"] for s in seeds]
        rho_fs = [per_seed[s][key]["splits"]["val_fastslow"]["spearman_rho"] for s in seeds]
        dep_zh = [per_seed[s][key]["splits"]["val_zh"]["mean_depth"] for s in seeds]
        dep_en = [per_seed[s][key]["splits"]["val_en"]["mean_depth"] for s in seeds]
        dep_math = [per_seed[s][key]["splits"]["val_math"]["mean_depth"] for s in seeds]
        dep_fs = [per_seed[s][key]["splits"]["val_fastslow"]["mean_depth"] for s in seeds]

        fast_acc = [per_seed[s][key]["exam"]["fast"]["acc"] * 100.0 for s in seeds]
        slow_acc = [per_seed[s][key]["exam"]["slow"]["acc"] * 100.0 for s in seeds]
        chain_acc = [per_seed[s][key]["exam"]["by_task"]["slow/chain_hop"] * 100.0 for s in seeds]
        trace_acc = [per_seed[s][key]["exam"]["by_task"]["slow/state_trace"] * 100.0 for s in seeds]
        arith_acc = [per_seed[s][key]["exam"]["by_task"]["slow/arith_multi"] * 100.0 for s in seeds]
        fast_ans_d = [per_seed[s][key]["exam"]["fast"]["ans_depth"] for s in seeds]
        slow_ans_d = [per_seed[s][key]["exam"]["slow"]["ans_depth"] for s in seeds]
        slow_fil_d = [per_seed[s][key]["exam"]["slow"]["filler_depth"] for s in seeds]

        flops = [per_seed[s][key]["cum_flops_PF"] for s in seeds]
        params = float(per_seed[42][key]["params_M"])
        train_tps = [per_seed[s][key]["train_tok_s"] / 1e3 for s in seeds]
        prefill_tps = [per_seed[s][key]["gpu_bench"]["prefill_B16_T512_tok_s"] / 1e3 for s in seeds]
        vram = [per_seed[s][key]["peak_vram_mb"] for s in seeds]

        # Extract tokens_seen and 2.6PF / 6.5PF interpolated val losses from metrics.jsonl
        toks_m, l_26, l_65 = [], [], []
        for s in seeds:
            pts = [
                json.loads(line)
                for line in (stage_dir / f"seed_{s}" / key / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(line).get("type") == "eval"
            ]
            xs = np.asarray([p["cum_flops"] / 1e15 for p in pts], dtype=np.float64)
            ys = np.asarray([p["avg_val_loss"] for p in pts], dtype=np.float64)
            toks_m.append(pts[-1]["tokens_seen"] / 1e6)
            l_26.append(float(np.interp(2.6, xs, ys)))
            l_65.append(float(np.interp(6.5, xs, ys)))

        wins_c0 = sum(per_seed[s][key]["overall"]["loss"] < per_seed[s]["c0_vanilla_moe"]["overall"]["loss"] for s in seeds)
        wins_c1 = sum(per_seed[s][key]["overall"]["loss"] < per_seed[s]["c1_block_loop"]["overall"]["loss"] for s in seeds)

        # Aggregate discrete step histogram
        all_keys = sorted({k for s in seeds for k in per_seed[s][key]["inner_diag"].get("step_hist_pct", {})}, key=int)
        step_hist = {
            k: round(float(np.mean([per_seed[s][key]["inner_diag"].get("step_hist_pct", {}).get(k, 0.0) for s in seeds])), 1)
            for k in all_keys
        }

        rec = {
            "model_id": key,
            "model_name": label,
            "params_M": round(params, 2),
            "cum_flops_PF_mean": round(float(np.mean(flops)), 3),
            "tokens_M_mean": round(float(np.mean(toks_m)), 1),
            "mean_ffn_steps": round(float(np.mean(d_mean)), 2),
            "val_loss_mean": round(float(np.mean(v_loss)), 4),
            "val_loss_std": round(float(np.std(v_loss, ddof=1)), 4),
            "delta_vs_c0": round(float(np.mean(v_loss)) - c0_mean_loss, 4),
            "delta_vs_c1": round(float(np.mean(v_loss)) - c1_mean_loss, 4),
            "wins_vs_c0": f"{wins_c0}/3",
            "wins_vs_c1": f"{wins_c1}/3",
            "val_zh_mean": round(float(np.mean(v_zh)), 4),
            "val_en_mean": round(float(np.mean(v_en)), 4),
            "val_math_mean": round(float(np.mean(v_math)), 4),
            "val_fastslow_mean": round(float(np.mean(v_fs)), 4),
            "loss_easy50_mean": round(float(np.mean(v_e50)), 4),
            "loss_mid30_mean": round(float(np.mean(v_m30)), 4),
            "loss_hard20_mean": round(float(np.mean(v_h20)), 4),
            "loss_2_6PF_mean": round(float(np.mean(l_26)), 4),
            "loss_6_5PF_mean": round(float(np.mean(l_65)), 4),
            "fast_acc_mean": round(float(np.mean(fast_acc)), 1),
            "fast_acc_std": round(float(np.std(fast_acc, ddof=1)), 1),
            "slow_acc_mean": round(float(np.mean(slow_acc)), 1),
            "slow_acc_std": round(float(np.std(slow_acc, ddof=1)), 1),
            "chain_hop_mean": round(float(np.mean(chain_acc)), 1),
            "state_trace_mean": round(float(np.mean(trace_acc)), 1),
            "arith_multi_mean": round(float(np.mean(arith_acc)), 1),
            "spearman_overall": round(float(np.mean(rho_ov)), 3),
            "spearman_zh": round(float(np.mean(rho_zh)), 3),
            "spearman_en": round(float(np.mean(rho_en)), 3),
            "spearman_math": round(float(np.mean(rho_math)), 3),
            "spearman_fastslow": round(float(np.mean(rho_fs)), 3),
            "depth_zh": round(float(np.mean(dep_zh)), 2),
            "depth_en": round(float(np.mean(dep_en)), 2),
            "depth_math": round(float(np.mean(dep_math)), 2),
            "depth_fastslow": round(float(np.mean(dep_fs)), 2),
            "depth_easy50": round(float(np.mean(d_e50)), 2),
            "depth_hard20": round(float(np.mean(d_h20)), 2),
            "exam_fast_ans_depth": round(float(np.mean(fast_ans_d)), 2),
            "exam_slow_ans_depth": round(float(np.mean(slow_ans_d)), 2),
            "exam_slow_filler_depth": round(float(np.mean(slow_fil_d)), 2),
            "train_k_tok_s": round(float(np.mean(train_tps)), 1),
            "prefill_k_tok_s": round(float(np.mean(prefill_tps)), 1),
            "peak_vram_mb": round(float(np.mean(vram)), 0),
        }
        rows.append(rec)
        json_out["models"][key] = {
            **rec,
            "per_seed_val_loss": [round(x, 4) for x in v_loss],
            "per_seed_slow_acc": [round(x, 1) for x in slow_acc],
            "step_hist_pct": step_hist,
        }

    # Write CSV
    csv_path = out_dir / "stage1_12model_3seed.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Write JSON
    json_path = out_dir / "stage1_12model_3seed.json"
    json_path.write_text(json.dumps(json_out, indent=2), encoding="utf-8")

    # Write clean English Markdown
    lines = [
        "# Stage 1 Multi-Seed Scaling Benchmark (12 Models x 3 Seeds, 12.97 PF Compute Budget)",
        "",
        "All models are trained from scratch in BF16 on an NVIDIA RTX 5080 (16GB VRAM) across 3 random seeds (`42, 1337, 2026`) on the 120M-token bilingual corpus (Chinese FineWeb-Edu, English FineWeb-Edu, FineMath-4plus, and Controllable Fast/Slow Reasoning). Values report `Mean +/- Std`.",
        "",
        "## 1. Main Equal-Compute Language Modeling Results",
        "",
        "| Model | Params (M) | FLOPs (PF) | Tokens (M) | Val Loss (down) | Delta vs C0 | Delta vs C1 | Val-Zh | Val-En | Val-Math | Val-FS | Hard20 Loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_name']} (`{r['model_id']}`) | {r['params_M']:.2f} | {r['cum_flops_PF_mean']:.2f} | "
            f"{r['tokens_M_mean']:.1f} | **{r['val_loss_mean']:.4f} +/- {r['val_loss_std']:.4f}** | "
            f"{r['delta_vs_c0']:+.4f} | {r['delta_vs_c1']:+.4f} | {r['val_zh_mean']:.4f} | "
            f"{r['val_en_mean']:.4f} | {r['val_math_mean']:.4f} | {r['val_fastslow_mean']:.4f} | "
            f"{r['loss_hard20_mean']:.4f} |"
        )

    lines += [
        "",
        "## 2. Bilingual Fast/Slow Reasoning Exam & Hardware Efficiency",
        "",
        "| Model | Fast Acc (%) | Slow Acc (%) | Chain-Hop (%) | State-Trace (%) | Multi-Arith (%) | Train (k tok/s) | Prefill (k tok/s) | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_name']} | {r['fast_acc_mean']:.1f} +/- {r['fast_acc_std']:.1f} | "
            f"**{r['slow_acc_mean']:.1f} +/- {r['slow_acc_std']:.1f}** | {r['chain_hop_mean']:.1f} | "
            f"{r['state_trace_mean']:.1f} | {r['arith_multi_mean']:.1f} | {r['train_k_tok_s']:.1f} | "
            f"{r['prefill_k_tok_s']:.1f} | {r['peak_vram_mb']:.0f} |"
        )

    lines += [
        "",
        "## 3. Mechanistic Diagnostics: Difficulty Correlation (Spearman rho) & Per-Domain Compute",
        "",
        "| Model | rho Overall | rho (Zh / En / Math / FS) | Depth (Zh / En / Math / FS) | Easy50 Depth | Hard20 Depth |",
        "|---|---:|---|---|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_name']} | {r['spearman_overall']:+.3f} | "
            f"`{r['spearman_zh']:+.3f} / {r['spearman_en']:+.3f} / {r['spearman_math']:+.3f} / {r['spearman_fastslow']:+.3f}` | "
            f"`{r['depth_zh']:.2f} / {r['depth_en']:.2f} / {r['depth_math']:.2f} / {r['depth_fastslow']:.2f}` | "
            f"{r['depth_easy50']:.2f} | {r['depth_hard20']:.2f} |"
        )

    (out_dir / "stage1_12model_3seed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported Stage 1 results -> {csv_path}, {json_path}")


def export_phase1(root: Path, out_dir: Path) -> None:
    p1_json = root / "runs" / "phase1_24m" / "phase2_full_report.json"
    d = json.loads(p1_json.read_text(encoding="utf-8"))
    c0_loss = d["c0_vanilla_moe"]["overall"]["loss"]

    rows = []
    for key, label in PHASE1_ORDER:
        if key not in d:
            continue
        m = d[key]
        rows.append({
            "model_id": key,
            "model_name": label,
            "params_M": m["params_M"],
            "cum_flops_PF": m["cum_flops_PF"],
            "mean_ffn_steps": m["overall"]["mean_depth"],
            "val_loss": m["overall"]["loss"],
            "delta_vs_c0": round(m["overall"]["loss"] - c0_loss, 4),
            "val_zh": m["splits"]["val_zh"]["loss"],
            "val_en": m["splits"]["val_en"]["loss"],
            "val_math": m["splits"]["val_math"]["loss"],
            "val_fastslow": m["splits"]["val_fastslow"]["loss"],
            "loss_hard20": m["overall"]["loss_hard20"],
            "fast_acc": round(m["exam"]["fast"]["acc"] * 100.0, 1),
            "slow_acc": round(m["exam"]["slow"]["acc"] * 100.0, 1),
            "spearman_overall": round(m["overall"]["spearman_rho"], 4),
            "train_k_tok_s": round(m["train_tok_s"] / 1e3, 1),
            "prefill_k_tok_s": round(m["gpu_bench"]["prefill_B16_T512_tok_s"] / 1e3, 1),
            "peak_vram_mb": round(m["peak_vram_mb"], 0),
        })

    csv_path = out_dir / "phase1_24m_exploration.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Phase 1 Exploration & Ablation Suite (14 Architectures, 24M Tokens, Seed 42)",
        "",
        "| Model | Params (M) | FLOPs (PF) | Avg Steps | Val Loss (down) | Delta vs C0 | Fast Acc (%) | Slow Acc (%) | Prefill (k tok/s) | VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_name']} (`{r['model_id']}`) | {r['params_M']:.2f} | {r['cum_flops_PF']:.3f} | "
            f"{r['mean_ffn_steps']:.2f} | **{r['val_loss']:.4f}** | {r['delta_vs_c0']:+.4f} | "
            f"{r['fast_acc']:.1f} | {r['slow_acc']:.1f} | {r['prefill_k_tok_s']:.1f} | {r['peak_vram_mb']:.0f} |"
        )
    (out_dir / "phase1_24m_exploration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported Phase 1 results -> {csv_path}")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    export_stage1(repo_root, results_dir)
    export_phase1(repo_root, results_dir)
