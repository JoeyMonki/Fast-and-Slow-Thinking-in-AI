# Fast-Slow Loop-MoE Architecture Specification

This document specifies the unified parameter-matched (`~40.5M–41.9M`) model family implemented in [`src/model.py`](../src/model.py), culminating in **Fast-Slow Loop-MoE** (`c1c2_loop_skip`).

## 1. Shared Backbone Hyperparameters

All 17 evaluated architectures share an identical Transformer skeleton:

| Component | Setting | Notes |
|---|---|---|
| Vocabulary | `16,384` | Shared Byte-Level BPE tokenizer; weight-tied with LM head (`6.29M` params) |
| Hidden dimension `d_model` | `384` | Pre-RMSNorm (`eps = 1e-6`) |
| Effective depth `n_layers` | `6` | Layer 0 (`Prelude` dense) + 4 effective core MoE passes + Layer 5 (`Coda` dense) |
| Attention | `6` heads (`head_dim = 64`) | RoPE (`base = 10000`), causal SDPA (FlashAttention backend in BF16) |
| Dense FFN (Prelude / Coda) | SwiGLU, `d_ff_dense = 1536` | Matches active Top-2 FFN FLOPs (`2 x 768`) |
| Core MoE experts | `32` physical core experts total | SwiGLU, `d_ff = 768` (`0.88M` params/expert) |
| Sequence length | `512` | Document-packed, zero padding during training |

## 2. Fast-Slow Loop-MoE (`c1c2_loop_skip`)

Fast-Slow Loop-MoE fuses the only two architectures that lie on the empirical equal-FLOPs Pareto frontier:
1. **Whole-Block Iterative Looping (`C1`)**: The 4 effective core layers are parameterized by **2 physical layers** executed for **2 sequential loops** (Passes `p = 0, 1` in Loop 1; Passes `p = 2, 3` in Loop 2). Each physical layer owns `16` real SwiGLU experts (`2 x 16 = 32` total core experts, `40.56M` total parameters). Every pass maintains independent `Iter-RMSNorm_p`, router `W_r^(p)`, learnable residual scales `alpha_attn,p`, `alpha_ffn,p` (initialized to `1 / sqrt(2)`), and input anchor re-injection `beta_p * x_anchor` (`beta_init = 0.1`, where `x_anchor` is the Prelude output).
2. **Zero-Compute Skip Routing (`C2`)**: Each pass augments its `16` real experts with `16` parameter-free zero-compute skip slots (`32` routing slots total). A standard Softmax Top-2 router selects two slots per token under a Switch load-balancing loss (`coef = 0.01`). Zero-compute slots perform literally zero matrix multiplications (`Delta = 0`), yielding three per-pass execution paths:
   - **0-Step Fast Skip (`30.5%`)**: `(empty, empty)` -> pure residual bypass (`0` matmuls).
   - **1-Step Light Refine (`40.2%`)**: `(E_i, empty)` -> 1 expert with confidence-attenuated weight `p_E / (p_E + p_empty)`.
   - **2-Step Deep Fusion (`29.3%`)**: `(E_i, E_j)` -> 2 parallel SwiGLU experts at full capacity.

Across 3 seeds, core FFN calls average `0.99` steps/pass (vs `2.00` in Vanilla MoE and Block-Loop MoE), saving `~18%` total FLOPs/token and reinvesting those FLOPs into `+22.4%` more training tokens (`122.4M` vs `100.0M`) and optimizer steps within an identical `12.97 PF` compute budget.

## 3. Complete Architecture Taxonomy (17 Variants)

| Group | Arch ID (`ModelConfig.arch`) | Core Mechanism | Params (M) | Evaluated In |
|---|---|---|---:|---|
| Baselines | `c0_vanilla_moe` | 4 layers x 8 real experts, Top-2 (`2.0x`) | 41.71 | Phase 1 & Stage 1 |
| Baselines | `c0_scaled_05` | `C0` with `0.5x` residual scale (LoopTitan control) | 41.71 | Phase 1 |
| Baselines | `c1_block_loop` | 2 phys layers x 2 loops, 16 experts/phys, Top-2 (`2.0x`) | 40.53 | Phase 1 & Stage 1 |
| Baselines | `c2_moe_pp` | 4 layers x (8 real + 8 zero slots), Top-2 (`~1.0x`) | 41.72 | Phase 1 & Stage 1 (100M & Eq-FLOPs) |
| **Proposed** | **`c1c2_loop_skip`** | **Fast-Slow Loop-MoE: `C1` loop + `C2` 16 zero slots (`~1.0x`, Eq-FLOPs)** | **40.56** | **Stage 1 (3 seeds)** |
| Intra-Layer Depth | `e2_hetero_intra` | Fixed heterogeneous depths `[1,1,1,1,2,2,4,4]` + 8 zero slots (`2.0x`) | 41.73 | Phase 1 & Stage 1 |
| Intra-Layer Depth | `e2_hetero_rand` | Same depth histogram assigned uniformly at random (falsification control) | 41.75 | Phase 1 |
| Intra-Layer Depth | `c1e2_combo` | `C1` whole-block loop + heterogeneous depth pool `[8x1, 4x2, 4x4]` + 16 zeros | 40.58 | Phase 1 & Stage 1 |
| Learnable Depth | `e3a_learnable_depth` | Annealed ST Gumbel-Softmax per-expert depths in `{0,1,2,4}`, frozen at 25% | 41.76 | Phase 1 & Stage 1 |
| Token Early-Exit | `e3b_dynamic_intra` | Capacity-controlled intra-expert progressive early exit `{0,1,2,4}` | 41.76 | Phase 1 |
| Token Early-Exit | `e3b_dynamic_inter` | Capacity-controlled adaptive Chain-of-Experts early exit `{0,1,2,4}` | 41.75 | Phase 1 |
| Free-ACT | `e4_act_intra_auto` | Unconstrained ACT (`max=16`) per-expert halt heads, auto-tuned `lambda` | 41.92 | Phase 1 |
| Free-ACT | `e4_act_intra_free` | Unconstrained ACT (`max=16`) per-expert halt heads, fixed `lambda=0.01` | 41.92 | Phase 1 |
| Free-ACT | `e4_act_inter_auto` | Unconstrained ACT (`max=16`) inter-expert re-routing, auto-tuned `lambda` | 41.91 | Phase 1 |
| Free-ACT | `e4_act_inter_v2` | ACT (`max=8`) with explicit 0-step skip slots at Step 1 | 41.80 | Phase 1 |
| Block Early-Exit | `c1_block_early_exit` | `C1` + per-sequence `50%/25%/25%` exit at loops `1/2/4` + Hybrid KV cache | 40.56 | Stage 1 (3 seeds) |
| Dynamic Width | `c1_dyn_width` | `C1` + global-threshold Sigmoid dynamic width `0..6` experts/pass | 40.53 | Stage 1 (3 seeds) |
| Dynamic Width | `c1_dyn_width_perseq` | `C1` + per-sequence Top-`2T` competitive width `0..6` + ST width gate | 40.53 | Stage 1 (3 seeds) |
| 2D Adaptive | `c1_2d_width_depth` | `C1` combining `1/2/4` whole-block early exit + `0..6` dynamic width | 40.56 | Stage 1 (3 seeds) |
