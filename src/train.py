"""
Unified training runner for Spectrum-Loop MoE matched-FLOPs / matched-parameter benchmarks.

Key rigor guarantees:
- Identical token order across all architectures for a given seed.
- Exact tracking of ACTUAL executed FFN steps/token and cumulative FLOPs (no optimistic assumptions).
- Separate validation reporting on Val-Zh, Val-En, Val-MathCode, and Val-FastSlow.
- Periodic deep-expert inner-loop diagnostics (rel_delta, cosine similarity, hidden state norm).
- Support for E3a temperature annealing and automatic discrete depth freezing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from model import ModelConfig, SpectrumLoopLM


class MemmapDataset:
    def __init__(self, bin_path: Path, seq_len: int):
        self.path = Path(bin_path)
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.n_tokens = len(self.data)
        self.max_start = max(1, self.n_tokens - seq_len - 1)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        starts = rng.integers(0, self.max_start, size=batch_size)
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )

    def iter_sequential_batches(self, batch_size: int, max_batches: int, device: torch.device):
        stride = self.seq_len
        n_seqs = min(max_batches * batch_size, (self.n_tokens - 1) // stride)
        for b_start in range(0, n_seqs - batch_size + 1, batch_size):
            xs, ys = [], []
            for i in range(b_start, b_start + batch_size):
                s = i * stride
                xs.append(self.data[s : s + self.seq_len])
                ys.append(self.data[s + 1 : s + 1 + self.seq_len])
            x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device, non_blocking=True)
            yield x, y


@torch.no_grad()
def evaluate_split(
    model: SpectrumLoopLM,
    ds: MemmapDataset,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    use_bf16: bool = True,
    collect_diag: bool = False,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_steps = 0.0
    total_ent = 0.0
    n_batches = 0
    inner_rel_acc: List[List[float]] = []
    inner_cos_acc: List[List[float]] = []
    inner_norm_acc: List[List[float]] = []

    for x, y in ds.iter_sequential_batches(batch_size, max_batches, device):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model(x, y, collect_diag=(collect_diag and n_batches == 0))
        total_loss += out["ntp_loss"].item()
        total_steps += out["mean_ffn_steps"].item()
        total_ent += out["router_entropy"].item()
        if collect_diag and n_batches == 0:
            for st in out["layer_stats"]:
                if "inner_rel_delta" in st:
                    inner_rel_acc.append(st["inner_rel_delta"].tolist())
                    inner_cos_acc.append(st["inner_cos_sim"].tolist())
                    inner_norm_acc.append(st["inner_norm"].tolist())
        n_batches += 1

    model.train()
    if n_batches == 0:
        return {"loss": float("nan"), "ppl": float("nan"), "mean_steps": 0.0, "entropy": 0.0}
    mean_loss = total_loss / n_batches
    res: Dict[str, object] = {
        "loss": mean_loss,
        "ppl": math.exp(min(20.0, mean_loss)),
        "mean_steps": total_steps / n_batches,
        "entropy": total_ent / n_batches,
    }
    if inner_rel_acc:
        max_s = max(len(v) for v in inner_rel_acc)
        res["inner_rel_delta"] = [
            round(sum(v[s] for v in inner_rel_acc if s < len(v)) / sum(1 for v in inner_rel_acc if s < len(v)), 4)
            for s in range(max_s)
        ]
        res["inner_cos_sim"] = [
            round(sum(v[s] for v in inner_cos_acc if s < len(v)) / sum(1 for v in inner_cos_acc if s < len(v)), 4)
            for s in range(max_s)
        ]
        res["inner_norm"] = [
            round(sum(v[s] for v in inner_norm_acc if s < len(v)) / sum(1 for v in inner_norm_acc if s < len(v)), 3)
            for s in range(max_s)
        ]
    return res


def get_lr(step: int, max_steps: int, peak_lr: float, warmup_steps: int) -> float:
    min_lr = peak_lr * 0.1
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * ratio))


def build_optimizer(model: SpectrumLoopLM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "alpha" in name or "beta" in name or "depth_logits" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=torch.cuda.is_available(),
    )


def train_experiment(args: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    meta_path = data_dir / "meta.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    vocab_size = int(meta["vocab_size"])
    cfg = ModelConfig(
        arch=args.arch,
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        d_ff_dense=args.d_ff * 2,
        n_real_experts=args.n_real_experts,
        top_k=args.top_k,
        max_seq_len=args.seq_len,
        step_lora_rank=args.step_lora_rank,
        c0_resid_scale=args.c0_resid_scale,
        aux_balance_coef=args.aux_balance_coef,
        budget_loss_coef=args.budget_loss_coef,
        target_ffn_steps=args.target_ffn_steps,
        act_max_steps=args.act_max_steps,
        act_ponder_lambda=args.act_ponder_lambda,
    )

    model = SpectrumLoopLM(cfg).to(device)
    param_info = model.count_parameters()
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    train_ds = MemmapDataset(data_dir / "train.bin", args.seq_len)
    val_splits: Dict[str, MemmapDataset] = {}
    for split_name in ("val_zh", "val_en", "val_math", "val_fastslow"):
        p = data_dir / f"{split_name}.bin"
        if p.exists() and p.stat().st_size > (args.seq_len + 2) * 2:
            val_splits[split_name] = MemmapDataset(p, args.seq_len)

    tokens_per_opt_step = args.batch_size * args.grad_accum * args.seq_len
    use_flops_budget = args.target_flops > 0.0
    max_steps = 10000 if use_flops_budget else max(1, args.total_tokens // tokens_per_opt_step)
    warmup_steps = max(10, int(max_steps * 0.05))
    e3a_freeze_step = int(max_steps * 0.25)
    eval_flops_step = args.target_flops / 10.0 if use_flops_budget else 0.0
    next_eval_idx = 1

    run_dir = Path(args.out_dir) / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"

    budget_desc = (
        f"target_flops={args.target_flops/1e15:.3f}PF"
        if use_flops_budget
        else f"steps={max_steps} ({max_steps*tokens_per_opt_step/1e6:.2f}M tok)"
    )
    print(
        f"\n=== [{args.exp_name}] arch={args.arch} | params={param_info['total']/1e6:.2f}M "
        f"| {budget_desc} "
        f"| B={args.batch_size}x{args.grad_accum}x{args.seq_len} | seed={args.seed} ==="
    )

    rng = np.random.default_rng(args.seed + 1000)
    cum_flops = 0.0
    tokens_seen = 0
    t_start = time.perf_counter()
    t_last = t_start
    tokens_since_log = 0
    history_evals: List[Dict[str, object]] = []
    frozen_e3a_depths = None
    actual_steps = 0

    with open(log_path, "w", encoding="utf-8") as log_f:
        for step in range(1, max_steps + 1):
            actual_steps = step
            if use_flops_budget:
                # FLOPs-progress cosine LR schedule matching C0/C1's 5% warmup -> 10% min_lr decay identically
                progress = min(1.0, cum_flops / args.target_flops)
                if progress < 0.05:
                    lr = args.lr * max(progress / 0.05, 1.0 / 180.0)
                else:
                    ratio = (progress - 0.05) / 0.95
                    lr = args.lr * 0.1 + 0.5 * (args.lr * 0.9) * (1.0 + math.cos(math.pi * ratio))
            else:
                lr = get_lr(step - 1, max_steps, args.lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # E3a annealing schedule
            if args.arch == "e3a_learnable_depth":
                if step < e3a_freeze_step:
                    frac = step / max(1, e3a_freeze_step)
                    temp = 2.0 * (0.1 ** frac)  # 2.0 -> 0.2
                    model.set_e3a_temp(temp)
                elif step == e3a_freeze_step:
                    frozen_e3a_depths = model.freeze_e3a()
                    print(f"  [E3a] Frozen learned expert depths at step {step}: {frozen_e3a_depths}")

            # E4 ACT ponder-cost linear warmup (first 10% of steps) so experts learn useful features before paying tax
            if args.arch.startswith("e4_act_"):
                ponder_warm = max(10, int(max_steps * 0.10))
                model.set_ponder_warmup_scale(min(1.0, step / ponder_warm))

            optimizer.zero_grad(set_to_none=True)
            step_ntp = 0.0
            step_aux = 0.0
            step_ffn = 0.0
            step_ent = 0.0

            for _ in range(args.grad_accum):
                x, y = train_ds.sample_batch(args.batch_size, rng, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(x, y, collect_diag=False)
                    loss = out["loss"] / args.grad_accum
                loss.backward()
                step_ntp += out["ntp_loss"].item() / args.grad_accum
                step_aux += out["aux_loss"].item() / args.grad_accum
                step_ffn += out["mean_ffn_steps"].item() / args.grad_accum
                step_ent += out["router_entropy"].item() / args.grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tokens_seen += tokens_per_opt_step
            tokens_since_log += tokens_per_opt_step
            step_flops = model.estimate_flops_per_token(step_ffn) * tokens_per_opt_step
            cum_flops += step_flops

            reached_target = use_flops_budget and (cum_flops >= args.target_flops)
            is_last_step = reached_target or (step == max_steps)

            if step == 1 or step % args.log_interval == 0 or is_last_step:
                now = time.perf_counter()
                dt = max(1e-6, now - t_last)
                tps = tokens_since_log / dt
                peak_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
                rec = {
                    "type": "train",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "cum_flops": cum_flops,
                    "train_ntp": round(step_ntp, 4),
                    "aux_loss": round(step_aux, 5),
                    "mean_ffn_steps": round(step_ffn, 3),
                    "router_entropy": round(step_ent, 3),
                    "lr": round(lr, 6),
                    "tok_per_sec": round(tps, 1),
                    "peak_vram_mb": round(peak_mb, 1),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"  step {step:4d} | tok={tokens_seen/1e6:6.2f}M | flops={cum_flops/1e15:5.2f}PF | "
                    f"ntp={step_ntp:.4f} | ffn_steps={step_ffn:.2f} | ent={step_ent:.2f} | "
                    f"{tps/1e3:5.1f}k tok/s | vram={peak_mb:.0f}MB"
                )
                t_last = now
                tokens_since_log = 0

            do_eval = False
            if use_flops_budget:
                if cum_flops >= next_eval_idx * eval_flops_step or is_last_step:
                    do_eval = True
                    while next_eval_idx <= 10 and cum_flops >= next_eval_idx * eval_flops_step:
                        next_eval_idx += 1
            else:
                do_eval = (step % args.eval_interval == 0) or is_last_step

            if do_eval:
                eval_res: Dict[str, object] = {
                    "type": "eval",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "cum_flops": cum_flops,
                    "splits": {},
                }
                split_msgs = []
                for sname, sds in val_splits.items():
                    ev = evaluate_split(
                        model, sds, args.eval_batch_size, args.eval_batches, device,
                        collect_diag=(sname == "val_fastslow"),
                    )
                    eval_res["splits"][sname] = ev
                    split_msgs.append(f"{sname}={ev['loss']:.4f}(s={ev['mean_steps']:.2f})")
                avg_val = sum(v["loss"] for v in eval_res["splits"].values()) / max(1, len(eval_res["splits"]))
                eval_res["avg_val_loss"] = avg_val
                history_evals.append(eval_res)
                log_f.write(json.dumps(eval_res) + "\n")
                log_f.flush()
                print(f"  [EVAL step {step} | {cum_flops/1e15:.2f}PF | {tokens_seen/1e6:.1f}M tok] avg={avg_val:.4f} | " + " | ".join(split_msgs))

            if is_last_step:
                break

    elapsed = time.perf_counter() - t_start
    final_eval = history_evals[-1] if history_evals else {}
    summary = {
        "exp_name": args.exp_name,
        "config": asdict(cfg),
        "params": param_info,
        "seed": args.seed,
        "total_steps": actual_steps,
        "tokens_seen": tokens_seen,
        "cum_flops": cum_flops,
        "elapsed_sec": round(elapsed, 2),
        "avg_tok_per_sec": round(tokens_seen / max(1e-6, elapsed), 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1) if device.type == "cuda" else 0.0,
        "frozen_e3a_depths": frozen_e3a_depths,
        "final_eval": final_eval,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    torch.save(
        {
            "config": asdict(cfg),
            "model_state": model.state_dict(),
            "summary": summary,
        },
        run_dir / "checkpoint.pt",
    )
    print(f"=== Done [{args.exp_name}] in {elapsed:.1f}s | saved to {run_dir} ===")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Spectrum-Loop MoE model variant")
    p.add_argument("--exp_name", type=str, required=True)
    p.add_argument("--arch", type=str, required=True)
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--total_tokens", type=int, default=20_000_000)
    p.add_argument("--target_flops", type=float, default=0.0)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--eval_batches", type=int, default=24)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=6)
    p.add_argument("--d_ff", type=int, default=768)
    p.add_argument("--n_real_experts", type=int, default=8)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--step_lora_rank", type=int, default=0)
    p.add_argument("--c0_resid_scale", type=float, default=1.0)
    p.add_argument("--aux_balance_coef", type=float, default=0.01)
    p.add_argument("--budget_loss_coef", type=float, default=0.05)
    p.add_argument("--target_ffn_steps", type=float, default=2.0)
    p.add_argument("--act_max_steps", type=int, default=16)
    p.add_argument("--act_ponder_lambda", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_interval", type=int, default=25)
    p.add_argument("--eval_interval", type=int, default=150)
    return p.parse_args()


if __name__ == "__main__":
    train_experiment(parse_args())
