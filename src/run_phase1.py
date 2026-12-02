"""
Run the full matched-FLOPs / matched-parameter Phase 1 comparison suite on RTX 5080:
  1. c0_vanilla_moe     : Standard MoE baseline (8x1-loop, Top-2 => 2.0x)
  2. c1_block_loop      : Q1 Whole-Block Fixed Loop-MoE (LoopMoE+LOOM recipe, 2.0x)
  3. e2_hetero_intra    : Q2 Fixed Heterogeneous Depth Expert Pool (8x0 + 4x1 + 2x2 + 2x4, Top-2 => 2.0x)
  4. e2_hetero_rand     : E2-R Airtight Falsification Control (learned semantic routing + random depths => 2.0x)
  5. e3a_learnable_depth: Q3a Per-Expert Learnable Depth (annealed ST Gumbel-Softmax -> frozen => 2.0x)
  6. e3b_dynamic_intra  : Q3b-Intra Token-level Early Exit inside single chosen expert ({0,1,2,4,8} => 2.0x)
  7. e3b_dynamic_inter  : Q3b-Inter Token-level Early Exit with per-step re-routing (Adaptive CoE => 2.0x)

Then automatically runs 4-dimension evaluation & generates the Markdown report + HTML token depth heatmaps.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_GROUPS = [
    ("c0_vanilla_moe", "c0_vanilla_moe", []),
    ("c1_block_loop", "c1_block_loop", []),
    ("e2_hetero_intra", "e2_hetero_intra", []),
    ("e2_hetero_rand", "e2_hetero_rand", []),
    ("e3a_learnable_depth", "e3a_learnable_depth", []),
    ("e3b_dynamic_intra", "e3b_dynamic_intra", []),
    ("e3b_dynamic_inter", "e3b_dynamic_inter", []),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Run full Spectrum-Loop MoE Phase 1 benchmark suite")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--total_tokens", type=int, default=32_000_000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_interval", type=int, default=200)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--groups", type=str, default="", help="Optional comma-separated subset of exp names")
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()

    src_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = [g.strip() for g in args.groups.split(",") if g.strip()] if args.groups else None
    groups = [g for g in DEFAULT_GROUPS if wanted is None or g[0] in wanted]

    for exp_name, arch, extra in groups:
        ckpt = out_dir / exp_name / "checkpoint.pt"
        if args.skip_existing and ckpt.exists():
            print(f"[skip] {exp_name} already has checkpoint at {ckpt}")
            continue
        cmd = [
            sys.executable,
            str(src_dir / "train.py"),
            "--exp_name", exp_name,
            "--arch", arch,
            "--data_dir", args.data_dir,
            "--out_dir", str(out_dir),
            "--total_tokens", str(args.total_tokens),
            "--batch_size", str(args.batch_size),
            "--grad_accum", str(args.grad_accum),
            "--seq_len", str(args.seq_len),
            "--lr", str(args.lr),
            "--seed", str(args.seed),
            "--eval_interval", str(args.eval_interval),
            "--log_interval", str(args.log_interval),
            *extra,
        ]
        print(f"\n>>> Launching: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    eval_cmd = [
        sys.executable,
        str(src_dir / "eval_diagnostics.py"),
        "--data_dir", args.data_dir,
        "--runs_dir", str(out_dir),
        "--out_report", str(out_dir / "phase1_report.md"),
    ]
    print(f"\n>>> Running 4-Dimension Evaluation: {' '.join(eval_cmd)}")
    subprocess.run(eval_cmd, check=True)


if __name__ == "__main__":
    main()
