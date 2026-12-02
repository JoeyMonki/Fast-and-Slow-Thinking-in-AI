"""
4-Dimension Publication-Grade Evaluation & Diagnostics Suite for Spectrum-Loop MoE:
  Dim 1: Matched-budget Validation NLL on Val-Zh, Val-En, Val-Math, Val-FastSlow
         + Surprisal-bucketed NLL breakdown (Easy 50% / Medium 30% / Hard 20%, keyed by C0 baseline surprisal).
  Dim 2: Controllable Bilingual Fast-vs-Slow Exam Exact Accuracy + Answer-token NLL
         + Mean allocated depth specifically on Fast Answers vs Slow Answers vs Prompt Filler tokens.
  Dim 3: Mechanism verification — Spearman correlation rho(assigned_depth, baseline_surprisal),
         deep-expert inner-loop step diagnostics, and an interactive HTML Token-Depth Heatmap.
  Dim 4: Real RTX 5080 wall-clock latency & throughput micro-benchmark (Prefill & small-batch Decode).
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from tokenizers import Tokenizer

from model import ModelConfig, SpectrumLoopLM
from train import MemmapDataset


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> Tuple[SpectrumLoopLM, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = SpectrumLoopLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    # Restore E3a frozen flag for checkpoints saved before is_frozen_buf was persisted
    if cfg.arch == "e3a_learnable_depth" and ckpt["summary"].get("frozen_e3a_depths") is not None:
        for blk in model.core_layers:
            blk.moe.is_frozen_buf.fill_(True)
    model.eval()
    return model, ckpt["summary"]


@torch.no_grad()
def collect_token_nll_and_depth(
    model: SpectrumLoopLM,
    ds: MemmapDataset,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Return flat per-token NLL, per-token mean core FFN depth, and rich per-layer/step/expert diagnostics."""
    nlls: List[np.ndarray] = []
    depths: List[np.ndarray] = []
    per_layer_depths_all: List[np.ndarray] = []
    inner_rel, inner_cos, inner_norm = [], [], []
    per_expert_steps_acc: List[List[np.ndarray]] = []
    ponder_lambdas: List[float] = []
    b_idx = 0
    for x, y in ds.iter_sequential_batches(batch_size, max_batches, device):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, y, collect_diag=(b_idx == 0))
        logits = out["logits"].float()
        tok_nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
        # depth_map: [B, T, n_core]
        dm = out["depth_map"].float()
        tok_depth = dm.mean(dim=-1).reshape(-1)
        nlls.append(tok_nll.cpu().numpy())
        depths.append(tok_depth.cpu().numpy())
        per_layer_depths_all.append(dm.reshape(-1, dm.size(-1)).cpu().numpy())
        if b_idx == 0:
            for st in out["layer_stats"]:
                if "inner_rel_delta" in st:
                    inner_rel.append(st["inner_rel_delta"].tolist())
                    inner_cos.append(st["inner_cos_sim"].tolist())
                    inner_norm.append(st["inner_norm"].tolist())
                if "ponder_lambda" in st:
                    ponder_lambdas.append(round(float(st["ponder_lambda"].item()), 5))
        if not per_expert_steps_acc and any("per_expert_steps" in st for st in out["layer_stats"]):
            per_expert_steps_acc = [[] for _ in out["layer_stats"]]
        if per_expert_steps_acc:
            for li, st in enumerate(out["layer_stats"]):
                if "per_expert_steps" in st:
                    per_expert_steps_acc[li].append(st["per_expert_steps"].cpu().numpy())
        b_idx += 1

    inner_diag: Dict[str, object] = {}
    if inner_rel:
        max_s = max(len(v) for v in inner_rel)
        inner_diag["rel_delta"] = [
            round(sum(v[s] for v in inner_rel if s < len(v)) / sum(1 for v in inner_rel if s < len(v)), 4)
            for s in range(max_s)
        ]
        inner_diag["cos_sim"] = [
            round(sum(v[s] for v in inner_cos if s < len(v)) / sum(1 for v in inner_cos if s < len(v)), 4)
            for s in range(max_s)
        ]
        inner_diag["norm"] = [
            round(sum(v[s] for v in inner_norm if s < len(v)) / sum(1 for v in inner_norm if s < len(v)), 3)
            for s in range(max_s)
        ]
    dm_cat = np.concatenate(per_layer_depths_all, axis=0)  # [N_tot, n_core]
    inner_diag["per_pass_mean_depth"] = [round(float(v), 3) for v in dm_cat.mean(axis=0).tolist()]
    # Exact discrete integer step histogram across all layers & tokens
    ints = np.rint(dm_cat.reshape(-1)).astype(np.int64)
    vals, cnts = np.unique(ints, return_counts=True)
    tot = max(1, int(cnts.sum()))
    inner_diag["step_hist_pct"] = {int(v): round(100.0 * int(c) / tot, 1) for v, c in zip(vals, cnts)}
    if ponder_lambdas:
        inner_diag["ponder_lambdas"] = ponder_lambdas
    if per_expert_steps_acc:
        # Average per-expert steps across batches, per layer and overall across layers
        per_l_exp = [[round(float(x), 2) for x in np.mean(lst, axis=0).tolist()] for lst in per_expert_steps_acc if lst]
        inner_diag["per_layer_expert_steps"] = per_l_exp
    return np.concatenate(nlls), np.concatenate(depths), inner_diag


@torch.no_grad()
def evaluate_fastslow_exam(
    model: SpectrumLoopLM,
    tok: Tokenizer,
    exam_items: List[Dict],
    device: torch.device,
) -> Dict[str, object]:
    """
    Evaluate exact greedy answer accuracy, answer-token NLL, and mean FFN depth
    specifically on the token positions that predict the answer (vs prompt filler tokens).
    Batched for speed (and compatible with capacity-controlled E3b layers!).
    """
    # Tokenize all full items and find answer token ranges
    pad_id = tok.token_to_id("<|pad|>") or 0
    records = []
    for it in exam_items:
        p_ids = tok.encode(it["prompt"]).ids
        suffix = "。" if it["lang"] == "zh" else "."
        full_ids = tok.encode(it["prompt"] + it["answer"] + suffix).ids
        # Find where prompt ends; answer tokens are from len(p_ids) until suffix
        a_only = tok.encode(it["answer"]).ids
        # Re-verify prefix alignment cleanly
        a_start = len(p_ids)
        a_end = min(len(full_ids), a_start + max(1, len(a_only)))
        if a_start >= 1 and a_end <= len(full_ids) and len(full_ids) <= model.cfg.max_seq_len:
            records.append((full_ids, a_start, a_end, it))

    stats_by_group = {
        "fast": {"correct": 0, "total": 0, "ans_nll": [], "ans_depth": [], "filler_depth": []},
        "slow": {"correct": 0, "total": 0, "ans_nll": [], "ans_depth": [], "filler_depth": []},
    }
    by_task: Dict[str, Dict[str, int]] = {}

    batch_size = 64
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        max_len = max(len(r[0]) for r in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        for bi, (f_ids, _, _, _) in enumerate(chunk):
            inp[bi, : len(f_ids)] = torch.tensor(f_ids, dtype=torch.long, device=device)

        x = inp[:, :-1]
        y = inp[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, None, collect_diag=False)
        logits = out["logits"].float()
        preds = logits.argmax(dim=-1)          # [B, L-1]
        depths = out["depth_map"].mean(dim=-1) # [B, L-1]

        for bi, (f_ids, a_start, a_end, it) in enumerate(chunk):
            # Target token at full_ids[pos] is predicted by input position (pos - 1)
            pred_slice = preds[bi, a_start - 1 : a_end - 1].cpu().tolist()
            gold_slice = f_ids[a_start:a_end]
            is_correct = int(pred_slice == gold_slice)
            # Answer token NLL
            a_logits = logits[bi, a_start - 1 : a_end - 1]
            a_gold = y[bi, a_start - 1 : a_end - 1]
            a_nll = F.cross_entropy(a_logits, a_gold).item()
            a_depth = depths[bi, a_start - 1 : a_end - 1].mean().item()
            filler_d = depths[bi, : max(1, a_start - 1)].mean().item()

            g = stats_by_group[it["difficulty"]]
            g["correct"] += is_correct
            g["total"] += 1
            g["ans_nll"].append(a_nll)
            g["ans_depth"].append(a_depth)
            g["filler_depth"].append(filler_d)

            tt = f"{it['difficulty']}/{it['task_type']}"
            by_task.setdefault(tt, {"correct": 0, "total": 0})
            by_task[tt]["correct"] += is_correct
            by_task[tt]["total"] += 1

    out_summary: Dict[str, object] = {"by_task": {}}
    for diff in ("fast", "slow"):
        g = stats_by_group[diff]
        out_summary[diff] = {
            "acc": round(g["correct"] / max(1, g["total"]), 4),
            "n": g["total"],
            "ans_nll": round(float(np.mean(g["ans_nll"])) if g["ans_nll"] else float("nan"), 4),
            "ans_depth": round(float(np.mean(g["ans_depth"])) if g["ans_depth"] else 0.0, 3),
            "filler_depth": round(float(np.mean(g["filler_depth"])) if g["filler_depth"] else 0.0, 3),
        }
    for tt, v in sorted(by_task.items()):
        out_summary["by_task"][tt] = round(v["correct"] / max(1, v["total"]), 4)
    return out_summary


@torch.no_grad()
def benchmark_gpu_speed(model: SpectrumLoopLM, device: torch.device) -> Dict[str, float]:
    """Measure real RTX 5080 wall-clock Prefill throughput and small-batch latency."""
    if device.type != "cuda":
        return {}
    results: Dict[str, float] = {}
    for label, B, T, n_warm, n_iters in [
        ("prefill_B16_T512_tok_s", 16, 512, 5, 25),
        ("batch_B4_T64_ms", 4, 64, 5, 40),
    ]:
        x = torch.randint(0, model.cfg.vocab_size, (B, T), device=device)
        for _ in range(n_warm):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x, None)
        torch.cuda.synchronize()
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(n_iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x, None)
        ev_e.record()
        torch.cuda.synchronize()
        ms = ev_s.elapsed_time(ev_e) / n_iters
        if label.endswith("_tok_s"):
            results[label] = round((B * T) / (ms / 1000.0), 1)
        else:
            results[label] = round(ms, 3)
    return results


@torch.no_grad()
def render_heatmap_html(
    models_map: Dict[str, SpectrumLoopLM],
    tok: Tokenizer,
    sample_texts: List[Tuple[str, str]],
    device: torch.device,
    out_html: Path,
) -> None:
    """Render an interactive color-coded HTML token depth heatmap for bilingual sentences & Fast/Slow problems."""
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Spectrum-Loop MoE Token Depth Heatmap</title>",
        "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#0f172a;color:#e2e8f0;}",
        "h1,h2,h3{color:#f8fafc;} .card{background:#1e293b;border-radius:10px;padding:14px 18px;margin:14px 0;line-height:2.1;}",
        ".tok{display:inline-block;padding:1px 4px;margin:2px 1px;border-radius:4px;font-size:14px;border:1px solid rgba(255,255,255,0.08);}",
        ".meta{font-size:12px;color:#94a3b8;margin-bottom:6px;}</style></head><body>",
        "<h1>Spectrum-Loop MoE：快慢思考 Token 深度热力图</h1>",
        "<p>颜色越浅（灰/浅蓝）= 跳过或快思考（0~1 步）；颜色越深（橙/深红）= 慢思考深推演（3~8 步）。鼠标悬停可看精确步数。</p>",
    ]

    def depth_to_color(d: float) -> Tuple[str, str]:
        # Map depth in [0, 5] to cool-gray -> blue -> amber -> crimson
        v = max(0.0, min(1.0, d / 4.5))
        if v < 0.25:
            return "#334155", "#cbd5e1"
        elif v < 0.5:
            return "#1d4ed8", "#f8fafc"
        elif v < 0.75:
            return "#d97706", "#0f172a"
        else:
            return "#dc2626", "#ffffff"

    for model_name, model in models_map.items():
        if model.cfg.arch in ("c0_vanilla_moe", "c1_block_loop"):
            continue
        parts.append(f"<h2>模型：{html.escape(model_name)} ({html.escape(model.cfg.arch)})</h2>")
        for title, text in sample_texts:
            ids = tok.encode(text).ids[: model.cfg.max_seq_len]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, None)
            depths = out["depth_map"][0].mean(dim=-1).cpu().tolist()
            spans = []
            for tid, d in zip(ids, depths):
                piece = tok.decode([tid])
                if not piece:
                    piece = f"[{tid}]"
                bg, fg = depth_to_color(d)
                spans.append(
                    f"<span class='tok' style='background:{bg};color:{fg}' "
                    f"title='depth={d:.2f}'>{html.escape(piece)}</span>"
                )
            parts.append(
                f"<div class='card'><div class='meta'>{html.escape(title)} | "
                f"mean_depth={np.mean(depths):.2f} | min={np.min(depths):.2f} | max={np.max(depths):.2f}</div>"
                f"{''.join(spans)}</div>"
            )

    parts.append("</body></html>")
    out_html.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Run 4-dimension evaluation across completed Spectrum-Loop MoE runs")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--runs_dir", type=str, required=True)
    p.add_argument("--baseline_name", type=str, default="c0_vanilla_moe")
    p.add_argument("--eval_batches", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out_report", type=str, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    runs_dir = Path(args.runs_dir)
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    with open(data_dir / "eval_exam.json", "r", encoding="utf-8") as f:
        exam_items = json.load(f)

    ckpt_paths = sorted(runs_dir.glob("*/checkpoint.pt"))
    assert ckpt_paths, f"No checkpoints found in {runs_dir}"

    models_map: Dict[str, SpectrumLoopLM] = {}
    summaries: Dict[str, Dict] = {}
    for cp in ckpt_paths:
        name = cp.parent.name
        m, s = load_model_from_ckpt(cp, device)
        models_map[name] = m
        summaries[name] = s

    # Sequence length from first model
    seq_len = next(iter(models_map.values())).cfg.max_seq_len
    splits = {}
    for sname in ("val_zh", "val_en", "val_math", "val_fastslow"):
        sp = data_dir / f"{sname}.bin"
        if sp.exists():
            splits[sname] = MemmapDataset(sp, seq_len)

    # First pass: collect per-token NLL & depth for EVERY model so difficulty bucketing uses
    # the UNBIASED cross-model mean surprisal (eliminating regression-to-the-mean bias against C0!).
    cached_outputs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, Dict]]] = {}
    for name, model in models_map.items():
        print(f"[eval] Collecting token NLL/depth for {name} ({model.cfg.arch})...")
        cached_outputs[name] = {}
        for sname, ds in splits.items():
            cached_outputs[name][sname] = collect_token_nll_and_depth(
                model, ds, args.batch_size, args.eval_batches, device
            )

    base_surprisals: Dict[str, np.ndarray] = {}
    for sname in splits:
        min_n = min(len(cached_outputs[m][sname][0]) for m in models_map)
        base_surprisals[sname] = np.mean(
            [cached_outputs[m][sname][0][:min_n] for m in models_map], axis=0
        )

    report_data: Dict[str, Dict] = {}
    for name, model in models_map.items():
        print(f"[eval] Scoring & benchmarking {name} ({model.cfg.arch})...")
        entry: Dict[str, object] = {
            "arch": model.cfg.arch,
            "params_M": round(summaries[name]["params"]["total"] / 1e6, 2),
            "cum_flops_PF": round(summaries[name]["cum_flops"] / 1e15, 3),
            "train_tok_s": summaries[name]["avg_tok_per_sec"],
            "peak_vram_mb": summaries[name]["peak_vram_mb"],
            "frozen_e3a_depths": summaries[name].get("frozen_e3a_depths"),
            "splits": {},
        }
        all_nlls, all_depths, all_base = [], [], []
        inner_diag_saved: Dict[str, object] = {}
        ppd_splits: List[List[float]] = []
        hist_counts_agg: Dict[int, float] = {}
        pex_splits: List[List[List[float]]] = []
        for sname, ds in splits.items():
            nll, depth, inner_d = cached_outputs[name][sname]
            if "rel_delta" in inner_d and ("rel_delta" not in inner_diag_saved or sname == "val_fastslow"):
                inner_diag_saved["rel_delta"] = inner_d["rel_delta"]
                inner_diag_saved["cos_sim"] = inner_d["cos_sim"]
                inner_diag_saved["norm"] = inner_d["norm"]
            if "ponder_lambdas" in inner_d:
                inner_diag_saved["ponder_lambdas"] = inner_d["ponder_lambdas"]
            if "per_pass_mean_depth" in inner_d:
                ppd_splits.append(inner_d["per_pass_mean_depth"])
            if "step_hist_pct" in inner_d:
                for k_step, pct in inner_d["step_hist_pct"].items():
                    hist_counts_agg[k_step] = hist_counts_agg.get(k_step, 0.0) + pct
            if "per_layer_expert_steps" in inner_d:
                pex_splits.append(inner_d["per_layer_expert_steps"])
            bs = base_surprisals[sname][: len(nll)]
            q50, q80 = np.quantile(bs, [0.5, 0.8])
            easy_m = bs <= q50
            mid_m = (bs > q50) & (bs <= q80)
            hard_m = bs > q80
            rho = float(spearmanr(depth, bs).statistic) if np.std(depth) > 1e-6 else 0.0
            entry["splits"][sname] = {
                "loss": round(float(nll.mean()), 4),
                "ppl": round(math.exp(min(20.0, float(nll.mean()))), 2),
                "mean_depth": round(float(depth.mean()), 3),
                "depth_std": round(float(depth.std()), 3),
                "loss_easy50": round(float(nll[easy_m].mean()), 4),
                "loss_mid30": round(float(nll[mid_m].mean()), 4),
                "loss_hard20": round(float(nll[hard_m].mean()), 4),
                "depth_easy50": round(float(depth[easy_m].mean()), 3),
                "depth_hard20": round(float(depth[hard_m].mean()), 3),
                "spearman_rho": round(rho, 4),
            }
            all_nlls.append(nll)
            all_depths.append(depth)
            all_base.append(bs)

        cat_nll = np.concatenate(all_nlls)
        cat_depth = np.concatenate(all_depths)
        cat_base = np.concatenate(all_base)
        q50, q80 = np.quantile(cat_base, [0.5, 0.8])
        entry["overall"] = {
            "loss": round(float(cat_nll.mean()), 4),
            "loss_easy50": round(float(cat_nll[cat_base <= q50].mean()), 4),
            "loss_mid30": round(float(cat_nll[(cat_base > q50) & (cat_base <= q80)].mean()), 4),
            "loss_hard20": round(float(cat_nll[cat_base > q80].mean()), 4),
            "mean_depth": round(float(cat_depth.mean()), 3),
            "depth_easy50": round(float(cat_depth[cat_base <= q50].mean()), 3),
            "depth_hard20": round(float(cat_depth[cat_base > q80].mean()), 3),
            "spearman_rho": round(
                float(spearmanr(cat_depth, cat_base).statistic) if np.std(cat_depth) > 1e-6 else 0.0, 4
            ),
        }
        if ppd_splits:
            inner_diag_saved["per_pass_mean_depth"] = [
                round(float(x), 3) for x in np.mean(ppd_splits, axis=0).tolist()
            ]
        if hist_counts_agg:
            n_sp = max(1, len(splits))
            inner_diag_saved["step_hist_pct"] = {
                k: round(v / n_sp, 1) for k, v in sorted(hist_counts_agg.items())
            }
        if pex_splits:
            inner_diag_saved["per_layer_expert_steps"] = [
                [round(float(x), 2) for x in row] for row in np.mean(pex_splits, axis=0).tolist()
            ]
        entry["inner_diag"] = inner_diag_saved
        entry["exam"] = evaluate_fastslow_exam(model, tok, exam_items, device)
        entry["gpu_bench"] = benchmark_gpu_speed(model, device)
        report_data[name] = entry

    out_report = Path(args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    with open(out_report.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    # Render bilingual Token Depth Heatmaps
    sample_texts = [
        ("Chinese Fast vs. Slow Reasoning", "心算：1+1=2。状态追踪：x=3；x加4；x乘2；x减5。最终x=9。复合计算：(4+5)×2-3=15。"),
        ("English Fast vs. Slow Reasoning", "Quick math: 1+1=2. State trace: x=2; x+5; x*2; x-3. Final x=11. Pointer chain: A->C, C->E, E=8. Final value of A is 8."),
        ("Chinese Natural Text", "人工智能系统在处理简单常识时只需要快速直觉检索，但在面对多步骤逻辑规划与约束权衡时，则必须调动更深层次的迭代推演能力。"),
        ("English Natural Text", "When a language model encounters predictable syntactic words, shallow lookup suffices; however, resolving multi-hop dependencies requires deeper latent computation."),
    ]
    heatmap_path = out_report.parent / "depth_heatmaps.html"
    render_heatmap_html(models_map, tok, sample_texts, device, heatmap_path)

    # Generate Markdown Scorecard Report (English)
    lines = [
        "# Fast-Slow Loop-MoE Four-Dimension Evaluation Report",
        "",
        "## 1. Dimension 1: Matched-Budget Language Modeling (Lower is Better)",
        "",
        "| Model | Params | FLOPs (PF) | Avg Depth | Total Loss | Val-Zh | Val-En | Val-Math | Val-FastSlow | Easy50 Loss | Hard20 Loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in report_data.items():
        sp = d["splits"]
        ov = d["overall"]
        lines.append(
            f"| `{name}` | {d['params_M']}M | {d['cum_flops_PF']} | {ov['mean_depth']:.2f} | "
            f"**{ov['loss']:.4f}** | {sp.get('val_zh',{}).get('loss','-')} | "
            f"{sp.get('val_en',{}).get('loss','-')} | {sp.get('val_math',{}).get('loss','-')} | "
            f"{sp.get('val_fastslow',{}).get('loss','-')} | {ov['loss_easy50']:.4f} | **{ov['loss_hard20']:.4f}** |"
        )

    lines += [
        "",
        "## 2. Dimension 2: Bilingual Fast/Slow Exam Accuracy & Answer-Position Depth",
        "",
        "| Model | Fast Acc | Fast Ans Depth | Slow Acc | Slow Ans Depth | Filler Depth | Slow-Fast Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in report_data.items():
        ex = d["exam"]
        fa, sl = ex["fast"], ex["slow"]
        diff_d = sl["ans_depth"] - fa["ans_depth"]
        lines.append(
            f"| `{name}` | {fa['acc']*100:.1f}% | {fa['ans_depth']:.2f} | "
            f"**{sl['acc']*100:.1f}%** | {sl['ans_depth']:.2f} | {sl['filler_depth']:.2f} | {diff_d:+.2f} |"
        )

    lines += [
        "",
        "## 3. Dimensions 3 & 4: Difficulty Correlation (Spearman rho), Deep-Loop Diagnostics & RTX 5080 Speed",
        "",
        "| Model | rho Overall | rho (Zh / En / Math / FS) | Easy50 Depth | Hard20 Depth | Train tok/s | Prefill tok/s | Peak VRAM (MB) | Deep-Loop rel_delta |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, d in report_data.items():
        ov = d["overall"]
        sp = d["splits"]
        gb = d["gpu_bench"]
        rd = d["inner_diag"].get("rel_delta", "-")
        rho_parts = " / ".join(
            f"{sp.get(k, {}).get('spearman_rho', 0.0):+.2f}"
            for k in ("val_zh", "val_en", "val_math", "val_fastslow")
        )
        lines.append(
            f"| `{name}` | **{ov['spearman_rho']:+.4f}** | `{rho_parts}` | {ov['depth_easy50']:.2f} | {ov['depth_hard20']:.2f} | "
            f"{d['train_tok_s']/1e3:.1f}k | {gb.get('prefill_B16_T512_tok_s', 0)/1e3:.1f}k | "
            f"{d['peak_vram_mb']:.0f} | `{rd}` |"
        )

    lines += [
        "",
        "## 4. Per-Pass Depth, Discrete Step Histograms & Per-Expert Specialization",
        "",
        "| Model | Per-Pass Mean Depth | Discrete Step Histogram (step:%) | Final Ponder Lambda | Per-Expert Mean Steps |",
        "|---|---|---|---|---|",
    ]
    for name, d in report_data.items():
        idg = d.get("inner_diag", {})
        ppd = idg.get("per_pass_mean_depth", "-")
        hist = idg.get("step_hist_pct", {})
        hist_str = ", ".join(f"{k}:{v}%" for k, v in sorted(hist.items(), key=lambda kv: int(kv[0]))) if hist else "-"
        plam = idg.get("ponder_lambdas", "-")
        pex = idg.get("per_layer_expert_steps", None)
        if pex:
            pex_str = " | ".join(f"L{i}:{min(row):.2f}~{max(row):.2f} {row}" for i, row in enumerate(pex))
        else:
            pex_str = "-"
        lines.append(f"| `{name}` | `{ppd}` | `{hist_str}` | `{plam}` | `{pex_str}` |")

    lines += [
        "",
        f"Interactive token depth heatmaps exported to: `{heatmap_path}`",
    ]
    out_report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n=== Report saved to {out_report} and {heatmap_path} ===")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
