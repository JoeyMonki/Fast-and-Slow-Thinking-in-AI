# Fast and Slow Thinking in AI

Official code, empirical benchmark data (50 training runs across 19 architectures, ~4.07B tokens), and paper for **Fast and Slow Thinking in AI** by **GuangYang Wu**, introducing **Fast-Slow Loop-MoE** (`c1c2_loop_skip`).

**Paper PDF:** [`paper/main.pdf`](paper/main.pdf) | **LaTeX Source:** [`paper/main.tex`](paper/main.tex) | **Repository:** https://github.com/JoeyMonki/Fast-and-Slow-Thinking-in-AI

![Fast-Slow Loop-MoE Architecture](paper/figures/fig1_architecture.png)

## Key Empirical Findings

Across **19 architectures** spanning fixed heterogeneous depth pools, annealed learnable depth, progressive early exit, unconstrained Adaptive Computation Time (ACT), whole-block early exit with Hybrid KV caching, and dynamic width (`0..6` experts), evaluated on **36 multi-seed runs (`12 models x 3 seeds`, `12.97 PF` equal-FLOPs budget)** plus **14 exploration/ablation runs**:

1. **Under-Trained False-Positive Crossover (`20M -> 30M` tokens)**: At `20M` tokens (`2.6 PF`), almost all dynamic/heterogeneous compute-reallocation architectures beat Vanilla MoE (`C0`). Past `30M` tokens (`3.9 PF`), **all six** fixed-budget reallocation models permanently cross *above* `C0` and `C1`, losing `0/3` seeds at `100M` tokens.
2. **Why Adaptive Compute Reallocation Fails on General LM NLL**:
   - Whole-block early exit (`D1`) is the **only** architecture that consistently learns genuine System 1 / System 2 difficulty correlation across all 3 seeds (`Spearman rho: +0.242 Zh, +0.290 En, +0.170 Math`), yet loses `+0.044` NLL to `C1` because cutting 50% of tokens to a shallow 4-layer floor incurs steep concave loss penalties while high-surprisal LM tokens are dominated by irreducible aleatoric entropy.
   - Global-threshold dynamic width (`D2`) suffers severe cross-domain hoarding (`Val-FastSlow: 3.77` vs `Val-Zh: 1.63` experts/token, `rho = -0.419`), while unbounded per-sequence competitive gating (`D2-PerSeq`) suffers bimodal collapse (`63.1%` tokens at `0` experts, `30.4%` at `6` experts).
3. **Skip-to-Scale + Whole-Block Looping (`Fast-Slow Loop-MoE`) Dominates Both Quality and Reasoning**:
   - Rather than reinvesting skipped FLOPs into deeper/wider computation on hard LM tokens, **Fast-Slow Loop-MoE** (`c1c2_loop_skip`) pairs **whole-block 2x iterative looping** with **MoE++ zero-compute skip slots (`16 real + 16 zero`)**, converting `~18%` FFN FLOPs savings directly into **`+22.4%` more training tokens and optimizer updates** at exact `12.97 PF`.
   - Beats every rival `3/3` seeds: **Val Loss `2.9916 +/- 0.0010`** (`-0.0332` vs `C1`, `-0.0384` vs `C0`), **Slow Multi-Step Reasoning `79.6 +/- 3.0%`** (`+5.5%` vs `C1`; **`70.5%`** on multi-step arithmetic vs `54.0%`), and lowest peak VRAM (`6,401 MB`).

## Headline Multi-Seed Results (`12.97 PF`, 3 Seeds: `42, 1337, 2026`)

| Architecture | Params | FLOPs (Tokens) | Val Loss (down) | Delta vs C0 | Slow Exam (%) | Multi-Arith (%) | Prefill (k tok/s) | VRAM (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Fast-Slow Loop-MoE (`c1c2_loop_skip`)** | **40.56M** | **12.97 PF (122.4M)** | **2.9916 +/- 0.0010** | **-0.0384** | **79.6 +/- 3.0** | **70.5** | 266.6 | **6401** |
| MoE++ Skip-Only Eq-FLOPs (`c2_moe_pp_eqflops`) | 41.72M | 12.97 PF (121.5M) | 2.9926 +/- 0.0087 | -0.0374 | 77.8 +/- 3.6 | 56.1 | **314.6** | 6492 |
| Block-Loop MoE (`c1_block_loop`) | 40.53M | 12.97 PF (100.0M) | 3.0248 +/- 0.0072 | -0.0051 | 74.1 +/- 1.7 | 54.0 | 275.4 | 6764 |
| Vanilla MoE (`c0_vanilla_moe`) | 41.71M | 12.97 PF (100.0M) | 3.0299 +/- 0.0035 | +0.0000 | 74.4 +/- 0.1 | 54.0 | 331.4 | 7047 |
| C1 + Global Dyn-Width (`c1_dyn_width`) | 40.53M | 12.97 PF (100.0M) | 3.0468 +/- 0.0096 | +0.0169 | 74.0 +/- 2.5 | 53.0 | 246.5 | 7098 |
| Hetero-Depth MoE (`e2_hetero_intra`) | 41.73M | 12.97 PF (100.0M) | 3.0475 +/- 0.0042 | +0.0175 | 72.6 +/- 1.4 | 52.5 | 258.4 | 7262 |
| Block-Loop + Hetero (`c1e2_combo`) | 40.58M | 12.97 PF (100.0M) | 3.0556 +/- 0.0103 | +0.0256 | 73.5 +/- 2.8 | 52.8 | 140.0 | 8056 |
| MoE++ Skip-Only 100M (`c2_moe_pp`) | 41.72M | 10.69 PF (100.0M) | 3.0558 +/- 0.0036 | +0.0259 | 74.3 +/- 2.8 | 49.4 | 324.5 | 6475 |
| C1 + Block Early-Exit (`c1_block_early_exit`) | 40.56M | 12.97 PF (100.0M) | 3.0688 +/- 0.0099 | +0.0389 | 74.9 +/- 5.1 | 54.9 | 135.7 | 6994 |
| 2D Width+Depth (`c1_2d_width_depth`) | 40.56M | 12.97 PF (100.0M) | 3.0811 +/- 0.0170 | +0.0512 | 72.9 +/- 4.8 | 47.7 | 121.9 | 7229 |
| Learnable Depth (`e3a_learnable_depth`) | 41.76M | 11.31 PF (100.0M) | 3.0925 +/- 0.0145 | +0.0625 | 68.7 +/- 1.8 | 41.0 | 327.0 | 10836 |
| C1 + Per-Seq Dyn-Width (`c1_dyn_width_perseq`) | 40.53M | 12.97 PF (100.0M) | 3.1390 +/- 0.0212 | +0.1091 | 67.6 +/- 3.1 | 38.6 | 242.0 | 6828 |

Full tables: [`results/stage1_12model_3seed.md`](results/stage1_12model_3seed.md) and [`results/phase1_24m_exploration.md`](results/phase1_24m_exploration.md).

## Repository Structure

```text
Fast-and-Slow-Thinking-in-AI/
├── paper/
│   ├── main.pdf                          # Compiled two-column preprint PDF
│   ├── main.tex                          # LaTeX source
│   ├── main.bbl                          # Compiled bibliography
│   ├── references.bib                    # BibTeX bibliography
│   ├── paper.md                          # Full manuscript in Markdown
│   └── figures/                          # High-resolution vector & raster figures (PDF + PNG + SVG)
├── results/                              # Clean machine-readable CSV, JSON, and Markdown tables
├── docs/                                 # Architecture and dataset documentation
└── src/
    ├── model.py                          # Unified 19-architecture PyTorch implementation
    ├── train.py                          # Matched-token & matched-FLOPs (--target_flops) BF16 trainer
    ├── eval_diagnostics.py               # 4-dimension evaluation & diagnostic suite
    ├── prepare_data.py                   # Parallel Parquet HTTP-Range streaming dataset builder
    ├── fastslow_synth.py                 # Controllable bilingual Fast/Slow reasoning benchmark
    ├── run_phase1.py                     # 14-model 24M exploration runner
    ├── run_stage1_scaling.py             # 12-model x 3-seed resumable scaling runner
    ├── export_results.py                 # Reproducible exporter for results/*.{csv,json,md}
    └── generate_paper_figures.py         # Single-command generator for all 5 paper figures
```

## Quick Reproduction

```bash
# 1. Install dependencies (CUDA 12.8+ for RTX 50-series Blackwell sm_120)
pip install -r requirements.txt

# 2. Build the 120M-token bilingual dataset + 5.4M disjoint validation splits
python src/prepare_data.py --preset stage1_120m --out_dir data/bilingual_120m

# 3. Run the complete 12-model x 3-seed equal-FLOPs scaling suite (resumable)
python src/run_stage1_scaling.py \
  --data_dir data/bilingual_120m \
  --out_dir runs/stage1_100m \
  --seeds 42,1337,2026 \
  --total_tokens 100000000 \
  --batch_size 32 --grad_accum 2 --seq_len 512 --lr 6e-4

# 4. Export structured CSV/JSON/Markdown tables and regenerate all 4 paper figures
python src/export_results.py
python src/generate_paper_figures.py
```

## Citation

```bibtex
@article{wu2026fastslow,
  title   = {Fast and Slow Thinking in AI},
  author  = {Wu, GuangYang},
  year    = {2026},
  url     = {https://github.com/JoeyMonki/Fast-and-Slow-Thinking-in-AI}
}
```
