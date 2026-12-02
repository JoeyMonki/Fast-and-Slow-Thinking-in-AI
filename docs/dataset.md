# Bilingual Dataset & Four-Dimension Evaluation Suite

## 1. Corpus Composition (`data/bilingual_120m`)

To evaluate both general language modeling and controllable algorithmic reasoning under high token-difficulty variance, we construct a strictly leakage-free bilingual corpus streamed via parallel HTTP Range Parquet row groups (`src/prepare_data.py`):

| Split / Source | HuggingFace Dataset | Train Tokens | Held-Out Val Tokens | Share |
|---|---|---:|---:|---:|
| Chinese Natural Language (`Val-Zh`) | `opencsg/Fineweb-Edu-Chinese-V2.1` | 54.0M | 1.5M | 45% |
| English Natural Language (`Val-En`) | `karpathy/fineweb-edu-100b-shuffle` | 36.0M | 1.5M | 30% |
| Mathematical Reasoning (`Val-Math`) | `HuggingFaceTB/finemath` (`finemath-4plus`) | 18.0M | 1.2M | 15% |
| Controllable Fast/Slow Reasoning (`Val-FastSlow`) | Procedural generator (`src/fastslow_synth.py`) | 12.0M | 1.2M | 10% |
| **Total** | | **120.0M** | **5.4M** | **100%** |

- **Leakage Prevention**: Validation splits are drawn from strictly disjoint Parquet shards/row groups and independent synthetic PRNG seeds (`val_seed != train_seed`).
- **Tokenization**: One shared `16,384`-vocab Byte-Level BPE tokenizer trained on the balanced bilingual mixture is reused across all experiments.
- **Exact FLOPs Accounting**: Every forward/backward optimization step computes exact realized FLOPs (`3x` forward matmul FLOPs) from actual executed core FFN expert calls per token, plus attention projections, causal SDPA, dense Prelude/Coda SwiGLU, and tied LM head.

## 2. Four-Dimension Diagnostic Protocol (`src/eval_diagnostics.py`)

1. **Dimension 1 — Matched-Budget Language Modeling**: Held-out NLL across `Val-Zh`, `Val-En`, `Val-Math`, and `Val-FastSlow`, plus unbiased surprisal-bucketed NLL (`Easy 50%` / `Mid 30%` / `Hard 20%`) where token difficulty is defined by the **cross-model mean surprisal** to eliminate regression-to-the-mean selection bias against any single baseline.
2. **Dimension 2 — Controllable Bilingual Fast-vs-Slow Exam (`1,200` items)**:
   - **Fast Reasoning (`600` items)**: Single-step arithmetic (`a+b`), direct key-value lookup, and local symbol copy.
   - **Slow Reasoning (`600` items)**: 4-hop pointer chaining (`chain_hop`), 3-step sequential variable state tracking (`state_trace`), and multi-operator parenthesized arithmetic (`arith_multi`), plus exact answer-position vs filler-position compute allocation.
3. **Dimension 3 — Mechanistic Verification**: Per-domain Spearman rank correlation `rho(allocated_compute, surprisal)`, discrete per-token step histograms, per-pass compute distribution, deep-loop relative state updates `||Delta h_t|| / ||h_{t-1}||`, and interactive HTML token-depth heatmaps.
4. **Dimension 4 — Real GPU Efficiency**: CUDA event micro-benchmarks on an NVIDIA RTX 5080 (16GB VRAM, PyTorch 2.8.0+cu128, BF16) reporting training throughput, prefill throughput (`B=16, T=512`), and peak allocated VRAM.
