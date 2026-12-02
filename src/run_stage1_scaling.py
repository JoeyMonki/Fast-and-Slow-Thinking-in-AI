"""
Resumable Multi-Seed Stage 1 Scaling Runner for the 6 Core Winning Groups:
  C0 (Vanilla MoE), C1 (Block-Loop MoE), C2 (MoE++), E2 (Hetero-Depth MoE),
  C1+E2 (Combo), E3a (Learnable Depth Warmup->Internalize).

Features:
- Strict 100M unique single-epoch tokens per model per seed (3051 steps @ B=32x2x512).
- 10 scaling checkpoints per run (every 10M tokens) for crisp Scaling Law curves.
- Fully resumable (`--skip_existing`), runs 4D evaluation + multi-seed aggregation after EVERY seed!
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


# Each entry: (exp_name, arch, target_flops_or_None)
# - target_flops=None        => strict 100M single-epoch tokens (12.97 PF for 2.0x models)
# - target_flops=12.9729e15  => exact Equal-FLOPs 12.973 PF matching C0 & C1 (reinvesting saved skip FLOPs into more tokens!)
WINNING_GROUPS = [
    ("c0_vanilla_moe", "c0_vanilla_moe", None),
    ("c1_block_loop", "c1_block_loop", None),
    ("c2_moe_pp", "c2_moe_pp", None),
    ("e2_hetero_intra", "e2_hetero_intra", None),
    ("c1e2_combo", "c1e2_combo", None),
    ("e3a_learnable_depth", "e3a_learnable_depth", None),
    ("c1_dyn_width", "c1_dyn_width", None),
    ("c1_block_early_exit", "c1_block_early_exit", None),
    ("c1_2d_width_depth", "c1_2d_width_depth", None),
    ("c2_moe_pp_eqflops", "c2_moe_pp", 12.9729e15),
    ("c1c2_loop_skip", "c1c2_loop_skip", 12.9729e15),
    ("c1_dyn_width_perseq", "c1_dyn_width_perseq", None),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Run multi-seed 100M-token Stage 1 scaling suite")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--seeds", type=str, default="42,1337,2026")
    p.add_argument("--total_tokens", type=int, default=100_000_000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--eval_interval", type=int, default=305)
    p.add_argument("--log_interval", type=int, default=200)
    p.add_argument("--skip_existing", action="store_true", default=True)
    args = p.parse_args()

    src_dir = Path(__file__).resolve().parent
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for seed in seeds:
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n==================== STAGE 1 (100M TOKENS) | SEED {seed} ====================", flush=True)
        for exp_name, arch, target_flops in WINNING_GROUPS:
            ckpt = seed_dir / exp_name / "checkpoint.pt"
            if args.skip_existing and ckpt.exists():
                print(f"[skip] seed_{seed}/{exp_name} already completed.", flush=True)
                continue
            cmd = [
                sys.executable,
                str(src_dir / "train.py"),
                "--exp_name", exp_name,
                "--arch", arch,
                "--data_dir", args.data_dir,
                "--out_dir", str(seed_dir),
                "--total_tokens", str(args.total_tokens),
                "--batch_size", str(args.batch_size),
                "--grad_accum", str(args.grad_accum),
                "--seq_len", str(args.seq_len),
                "--lr", str(args.lr),
                "--seed", str(seed),
                "--eval_interval", str(args.eval_interval),
                "--log_interval", str(args.log_interval),
                "--eval_batches", "32",
            ]
            if target_flops is not None:
                cmd += ["--target_flops", str(target_flops)]
            print(f"\n>>> [seed={seed}] Launching {exp_name} (target_flops={target_flops})", flush=True)
            subprocess.run(cmd, check=True)

        # Evaluate this seed immediately upon completion
        eval_cmd = [
            sys.executable,
            str(src_dir / "eval_diagnostics.py"),
            "--data_dir", args.data_dir,
            "--runs_dir", str(seed_dir),
            "--eval_batches", "40",
            "--out_report", str(seed_dir / "report.md"),
        ]
        print(f"\n>>> [seed={seed}] Running 4-Dimension Evaluation", flush=True)
        subprocess.run(eval_cmd, check=True)

        # Update cross-seed aggregated scaling summary & plots after EVERY completed seed!
        agg_cmd = [
            sys.executable,
            str(src_dir / "aggregate_scaling.py"),
            "--root_dir", str(out_root),
        ]
        print(f"\n>>> Updating Multi-Seed Scaling Report & Plots", flush=True)
        subprocess.run(agg_cmd, check=True)


if __name__ == "__main__":
    main()
