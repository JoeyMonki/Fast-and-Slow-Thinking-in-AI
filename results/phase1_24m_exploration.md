# Phase 1 Exploration & Ablation Suite (14 Architectures, 24M Tokens, Seed 42)

| Model | Params (M) | FLOPs (PF) | Avg Steps | Val Loss (down) | Delta vs C0 | Fast Acc (%) | Slow Acc (%) | Prefill (k tok/s) | VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Block-Loop MoE (C1) (`c1_block_loop`) | 40.53 | 3.112 | 2.00 | **4.2278** | -0.0541 | 68.0 | 46.8 | 318.2 | 6766 |
| Learnable Depth Annealed (E3a) (`e3a_learnable_depth`) | 41.76 | 2.862 | 1.01 | **4.2381** | -0.0438 | 62.3 | 49.8 | 373.2 | 10890 |
| Block-Loop + Hetero-Depth (C1+E2) (`c1e2_combo`) | 40.58 | 3.112 | 2.09 | **4.2385** | -0.0434 | 67.2 | 50.2 | 170.1 | 8211 |
| Hetero-Depth MoE (E2) (`e2_hetero_intra`) | 41.73 | 3.112 | 2.02 | **4.2411** | -0.0408 | 65.5 | 49.0 | 291.6 | 7413 |
| Free-ACT Inter-Expert v2 (max=8, 0-skip) (`e4_act_inter_v2`) | 41.80 | 3.008 | 2.17 | **4.2464** | -0.0355 | 67.8 | 47.2 | 71.9 | 6094 |
| MoE++ Skip-Only (C2) (`c2_moe_pp`) | 41.72 | 2.564 | 1.05 | **4.2486** | -0.0333 | 69.2 | 47.8 | 381.1 | 6407 |
| Free-ACT Intra-Expert (auto-lambda) (`e4_act_intra_auto`) | 41.92 | 3.158 | 2.11 | **4.2552** | -0.0267 | 69.0 | 44.5 | 26.3 | 7009 |
| Free-ACT Inter-Expert (auto-lambda) (`e4_act_inter_auto`) | 41.91 | 3.058 | 2.02 | **4.2564** | -0.0255 | 68.2 | 50.7 | 44.1 | 9195 |
| Free-ACT Intra-Expert (fixed-lambda) (`e4_act_intra_free`) | 41.92 | 2.843 | 1.45 | **4.2668** | -0.0151 | 67.8 | 44.2 | 33.6 | 7012 |
| Vanilla MoE (C0) (`c0_vanilla_moe`) | 41.71 | 3.112 | 2.00 | **4.2819** | +0.0000 | 64.5 | 44.8 | 384.0 | 7050 |
| Progressive Early-Exit Intra (E3b-Intra) (`e3b_dynamic_intra`) | 41.76 | 3.112 | 2.29 | **4.2843** | +0.0024 | 61.5 | 40.5 | 111.5 | 7773 |
| Vanilla MoE Resid-Scale 0.5 (LoopTitan Control) (`c0_scaled_05`) | 41.71 | 3.112 | 2.00 | **4.2926** | +0.0107 | 66.2 | 45.2 | 382.8 | 7043 |
| Progressive Early-Exit Inter (E3b-Inter) (`e3b_dynamic_inter`) | 41.75 | 3.112 | 2.14 | **4.3042** | +0.0223 | 60.0 | 44.2 | 143.1 | 7634 |
| Random-Depth Falsification Control (E2-Rand) (`e2_hetero_rand`) | 41.75 | 3.112 | 2.00 | **4.3265** | +0.0446 | 59.8 | 40.8 | 104.2 | 6829 |
