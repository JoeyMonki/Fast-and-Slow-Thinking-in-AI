# Fast and Slow Thinking in AI

**GuangYang Wu**  
*Independent Researcher*  
December 2, 2026  
Code & Data: https://github.com/JoeyMonki/Fast-and-Slow-Thinking-in-AI

---

## Abstract

Human cognition balances fast, intuitive lookup (System 1) against slow, iterative deliberation (System 2). Translating fast and slow thinking into AI language models has inspired a wave of adaptive-compute Mixture-of-Experts (MoE) architectures that skip computation on easy tokens and reallocate the saved FLOPs to deeper or wider computation on hard tokens. Despite compelling intuition, these mechanisms are rarely compared head-to-head under strict parameter parity, exact realized FLOPs accounting, multi-seed scaling, and real GPU throughput benchmarks. We conduct a controlled empirical study of **19 architectures** across **50 full training runs** (~4.07B bilingual tokens total) spanning fixed heterogeneous-depth MoE pools, annealed learnable depth, progressive early exit, unconstrained Adaptive Computation Time (ACT), whole-block early exit with Hybrid KV caching, and global or per-sequence dynamic width. Our multi-seed scaling benchmark (**12 models × 3 seeds** at an exact 12.97 PF compute budget) uncovers three decisive findings for building fast and slow thinking in AI:

1. **Under-trained single-seed runs (~20M tokens) produce severe false positives**: all adaptive reallocation designs beat Vanilla MoE at 2.6 PF yet flip permanently worse past a 20M→30M crossover (`0/3` seeds won at 100M tokens);
2. **Whole-block early exit (`D1`) is the *only* reallocation scheme that consistently learns genuine System-1/System-2 difficulty–compute correlation across all domains** (Spearman $\rho \in [+0.17, +0.29]$), yet loses `+0.044` nats NLL to uniform Block-Loop MoE due to shallow-floor concavity and irreducible aleatoric entropy in language modeling;
3. **Fusing whole-block iterative looping (slow deliberation) with zero-compute skip routing (fast intuitive bypass) into Fast-Slow Loop-MoE** converts ~18% per-token FFN savings directly into `+22.4%` more training tokens and optimizer updates at matched 12.97 PF compute. Across all 3 seeds, Fast-Slow Loop-MoE sweeps all 11 rivals with the lowest validation loss (**`2.9916 ± 0.0010`**, `-0.0332` vs. Block-Loop MoE and `-0.0384` vs. Vanilla MoE), highest multi-step slow reasoning accuracy (**`79.6 ± 3.0%`**, including **`70.5%`** on compositional arithmetic vs. `54.0%`), and lowest peak VRAM (**`6,401 MB`**).

---

## 1. Introduction

Standard Transformer language models (Vaswani et al., 2017) and sparse Mixture-of-Experts (MoE) variants (Shazeer et al., 2017; Fedus et al., 2022) allocate uniform computational depth and active expert width to every token, regardless of whether the token is a predictable syntactic filler or the decisive answer of a multi-step deduction. Inspired by dual-process theories of fast and slow thinking (Kahneman, 2011), two lines of research have explored moving AI systems beyond uniform compute allocation:

1. **Adaptive Compute Reallocation**: saving FLOPs on easy tokens (via zero-compute slots, capacity early exit, or halting gates) and reinvesting those FLOPs *within the same token budget* to run deeper iterative loops (Graves, 2016; Raposo et al., 2024; Bae et al., 2025; Wang et al., 2025) or wider concurrent expert sets on hard tokens.
2. **Whole-Block Iterative Looping and Zero-Compute Skipping**: separating the two primitives of fast and slow thinking by either looping shared Transformer blocks uniformly to boost parameter efficiency and iterative reasoning (Dehghani et al., 2019; Chen et al., 2026; He et al., 2026), or augmenting MoE layers with parameter-free zero-compute skip slots to cut per-token FLOPs (Jin et al., 2025).

A fundamental empirical question lies at the heart of fast and slow thinking in AI: *Under strict parameter parity and identical total training FLOPs, should compute saved by fast bypassing on easy tokens be reinvested into deeper/wider slow computation on hard tokens in-place, or cashed out into higher data throughput paired with uniform whole-block iterative looping?*

We answer this question across **19 parameter-matched (~40.5M–41.9M) architectures** evaluated over **50 complete training runs** (~4.07B tokens) on a unified bilingual benchmark with exact realized FLOPs accounting, unbiased cross-model surprisal bucketing, mechanistic difficulty–compute diagnostics, and real NVIDIA RTX 5080 CUDA micro-benchmarks.

---

## 2. Related Work

- **Sparse MoE, Heterogeneous Experts, and Zero-Compute Skipping**: Top-$K$ sparse MoE layers decouple parameter count from active FLOPs (Shazeer et al., 2017; Fedus et al., 2022), while auxiliary-loss-free bias updates balance expert load without gradient interference (Wang et al., 2024). HMoE (Wang et al., 2025) introduces variable-width experts, Chain-of-Experts (Wang et al., 2025) chains sequential intra-layer expert hops, and MoE++ (Jin et al., 2025) adds parameter-free zero-computation experts to bypass FFN matmuls on simple tokens.
- **Looped Transformers and Adaptive Depth**: Parameter-shared iterative depth originates in Universal Transformers (Dehghani et al., 2019) and Adaptive Computation Time (Graves, 2016). Recent scalable looped MoE recipes—LoopMoE (Chen et al., 2026) and LOOM (He et al., 2026)—stabilize recurrence with per-iteration normalization, independent loop routers, and input-anchor injection, while LoopTitan (Tian et al., 2026) warns that implicit residual scaling can confound optimizer comparisons. Mixture-of-Depths (Raposo et al., 2024) and Mixture-of-Recursions (Bae et al., 2025) explore dynamic token-level block skipping and recursion. Our study provides the first unified, strictly parameter- and FLOPs-matched multi-seed comparison spanning all of these paradigms alongside our proposed **Fast-Slow Loop-MoE**.

---

## 3. Methodology and Architecture Taxonomy

### 3.1 Unified Parameter-Matched Backbone
All 19 architectures share a 6-effective-layer Transformer skeleton (~40.5M–41.9M parameters): a weight-tied 16,384-vocab Byte-Level BPE embedding ($d_{\text{model}}=384$, 6.29M params), a dense Prelude block (Layer 0, $d_{\text{ff,dense}}=1536$), **4 effective core MoE passes** containing **32 physical SwiGLU core experts** ($d_{\text{ff}}=768$, 0.88M params/expert; Shazeer, 2020), a dense Coda block (Layer 5), final RMSNorm (Zhang & Sennrich, 2019), and RoPE causal self-attention (6 heads, $d_{\text{head}}=64$; Su et al., 2024).

### 3.2 Fast-Slow Loop-MoE (`c1c2_loop_skip`)

![Figure 1: Fast-Slow Loop-MoE Architecture](figures/fig1_architecture.png)

*Figure 1: Fast-Slow Loop-MoE macro architecture in classic Transformer style (a), zoomed-in Fast-Slow Skip-MoE Top-2 / 32-slot routing mechanism (b), and unrolled 4-pass execution flow with 3-seed equal-FLOPs results (c).*

1. **Whole-Block Iterative Core**: Two physical blocks repeat for $R=2$ sequential loops ($p \in \{0,1,2,3\}$, physical layer $l = p \bmod 2$), each holding 16 real SwiGLU experts (32 total core experts, 40.56M total parameters). Let $x_{\text{anchor}}$ be the Prelude output and $h^{(0)} = x_{\text{anchor}}$:
   $$u^{(p)} = \begin{cases} h^{(p)} & p = 0, \\ h^{(p)} + \beta_p x_{\text{anchor}} & p \ge 1, \end{cases}$$
   $$\hat{h}^{(p)} = h^{(p)} + \alpha_{\text{attn},p} \cdot \mathrm{Attn}^{(l)}\!\left(\mathrm{RMSNorm}_{\text{attn},p}(u^{(p)})\right),$$
   $$h^{(p+1)} = \hat{h}^{(p)} + \alpha_{\text{ffn},p} \cdot \mathrm{FastSlowMoE}_p^{(l)}\!\left(\mathrm{RMSNorm}_{\text{ffn},p}(\hat{h}^{(p)})\right).$$
2. **Zero-Compute Skip Routing (System-1 vs. System-2)**: Pass $p$'s linear router $W_r^{(p)} \in \mathbb{R}^{32 \times 384}$ scores 16 real SwiGLU experts and 16 zero-compute skip slots ($\varnothing$), selecting Top-2 via Softmax under a lightweight Switch load-balancing loss ($\text{coef}=0.01$). Zero slots execute literally zero matmuls on GPU, producing three paths measured across 3 seeds: **0-Step Fast Skip (`30.5%`)**, **1-Step Light Refine (`40.2%`)**, and **2-Step Deep Fusion (`29.3%`)**.

### 3.3 Exact Realized FLOPs Accounting
Every step records actual executed core FFN calls per token $\bar{s}$ and accumulates exact $3\times$ forward-plus-backward matmul FLOPs:
$$\mathrm{FLOPs}_{\text{tok}}(\bar{s}) = 3 \big[ L(8d^2 + 2Td) + 2(6d\,d_{\text{ff,dense}}) + 4\bar{s}(6d\,d_{\text{ff}}) + 2dV \big].$$
At $\bar{s}=2.00$, cost is `129.76M` FLOPs/token (`12.973 PF` over 100M tokens); at $\bar{s}\approx 0.99$, cost drops to `~106.0M` FLOPs/token (~18.3% reduction), enabling `122.4M` training tokens and `3,738` updates at exact `12.973 PF` under a FLOPs-aligned cosine LR schedule.

---

## 4. Experimental Setup

- **Corpus (`120M` train / `5.4M` strictly disjoint val)**: 45% Chinese (`Fineweb-Edu-Chinese-V2.1`), 30% English (`FineWeb-Edu`), 15% Math (`FineMath-4plus`), and 10% bilingual procedural Fast/Slow reasoning (`src/fastslow_synth.py`), sharing one 16,384-vocab Byte-Level BPE tokenizer and `seq_len = 512`.
- **Evaluation**: (1) 4-split NLL + unbiased cross-model mean-surprisal bucketing (`Easy50 / Mid30 / Hard20`); (2) 1,200-item bilingual Fast/Slow exam (`chain_hop`, `state_trace`, `arith_multi`); (3) per-domain Spearman $\rho$, discrete step histograms, and deep-loop `rel_delta`; (4) NVIDIA RTX 5080 CUDA-event prefill throughput & peak VRAM.
- **Training**: BF16 fused AdamW ($\beta_1=0.9, \beta_2=0.95$, `wd=0.1`, `lr=6e-4` with 5% warmup and cosine decay to `6e-5`, `B=32×2×512 = 32,768` tok/step) across 3 seeds (`42, 1337, 2026`).

---

## 5. Main Multi-Seed Scaling Results (12 Models × 3 Seeds, 12.97 PF)

![Figure 2: Multi-Seed Equal-FLOPs Scaling Curves](figures/fig2_scaling_curves.png)

*Figure 2: Multi-seed equal-FLOPs scaling curves across all 12 architectures (3 seeds, ±1 std shaded bands). Panel (f) highlights the 20M→30M crossover where all adaptive reallocation methods flip permanently above Vanilla MoE.*

![Figure 3: Quality-Compute and Reasoning-Speed Pareto Frontiers](figures/fig3_pareto_tradeoff.png)

*Figure 3: Quality–compute and slow-reasoning vs. RTX 5080 prefill speed Pareto frontiers across 3 seeds.*

### Table 1: Equal-Compute Language Modeling Results (3-Seed Mean ± Std)

| Architecture | Params | FLOPs (Tokens) | Val Loss ↓ | Δ vs C0 | >C1 | Val-Zh | Val-En | Val-Math | Val-FS | Hard20 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fast-Slow Loop-MoE** | 40.56M | 12.97 PF (122.4M) | **2.9916 ± 0.0010** | **-0.0384** | **3/3** | **4.3312** | 3.8241 | **3.1661** | **0.6449** | **7.7161** |
| MoE++ Eq-FLOPs | 41.72M | 12.97 PF (121.5M) | 2.9926 ± 0.0087 | -0.0374 | **3/3** | 4.3324 | **3.8224** | 3.1685 | 0.6470 | 7.7243 |
| C1 Block-Loop MoE | 40.53M | 12.97 PF (100.0M) | 3.0248 ± 0.0072 | -0.0051 | — | 4.3810 | 3.8610 | 3.2076 | 0.6495 | 7.7642 |
| C0 Vanilla MoE | 41.71M | 12.97 PF (100.0M) | 3.0299 ± 0.0035 | +0.0000 | 1/3 | 4.3869 | 3.8691 | 3.2120 | 0.6518 | 7.7638 |
| D2 Global Dyn-Width | 40.53M | 12.97 PF (100.0M) | 3.0468 ± 0.0096 | +0.0169 | 0/3 | 4.4204 | 3.8852 | 3.2307 | 0.6510 | 7.7936 |
| E2 Hetero-Depth MoE | 41.73M | 12.97 PF (100.0M) | 3.0475 ± 0.0042 | +0.0175 | 0/3 | 4.4235 | 3.8838 | 3.2319 | 0.6507 | 7.7998 |
| C1+E2 Loop+Hetero | 40.58M | 12.97 PF (100.0M) | 3.0556 ± 0.0103 | +0.0256 | 0/3 | 4.4310 | 3.8962 | 3.2378 | 0.6572 | 7.7999 |
| C2 MoE++ (100M tok) | 41.72M | **10.69 PF** (100.0M) | 3.0558 ± 0.0036 | +0.0259 | 0/3 | 4.4359 | 3.8950 | 3.2411 | 0.6513 | 7.8076 |
| D1 Block Early-Exit | 40.56M | 12.97 PF (100.0M) | 3.0688 ± 0.0099 | +0.0389 | 0/3 | 4.4384 | 3.9125 | 3.2724 | 0.6518 | 7.7981 |
| D3 2D Width+Depth | 40.56M | 12.97 PF (100.0M) | 3.0811 ± 0.0170 | +0.0512 | 0/3 | 4.4631 | 3.9200 | 3.2835 | 0.6579 | 7.8174 |
| E3a Annealed Depth | 41.76M | 11.31 PF (100.0M) | 3.0925 ± 0.0145 | +0.0625 | 0/3 | 4.4796 | 3.9386 | 3.2876 | 0.6639 | 7.8390 |
| D2-PerSeq Width | 40.53M | 12.97 PF (100.0M) | 3.1390 ± 0.0212 | +0.1091 | 0/3 | 4.5365 | 4.0001 | 3.3563 | 0.6631 | 7.8540 |

### Table 2: Bilingual Fast/Slow Reasoning Exam & Hardware Efficiency

| Architecture | Fast Acc (%) | Slow Acc (%) | Chain-Hop | State-Trace | Multi-Arith | Train (k/s) | Prefill (k/s) | VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fast-Slow Loop-MoE** | 95.1 ± 4.8 | **79.6 ± 3.0** | 100.0 | 59.8 | **70.5** | 150.3 | 266.6 | **6,401** |
| MoE++ Eq-FLOPs | 96.3 ± 5.9 | 77.8 ± 3.6 | 100.0 | **61.3** | 56.1 | 173.5 | 314.6 | 6,492 |
| C1 Block-Loop MoE | 95.8 ± 6.6 | 74.1 ± 1.7 | 100.0 | 53.8 | 54.0 | 158.6 | 275.4 | 6,764 |
| C0 Vanilla MoE | 95.9 ± 6.1 | 74.4 ± 0.1 | 100.0 | 53.6 | 54.0 | 173.0 | **331.4** | 7,047 |
| D2 Global Dyn-Width | 95.4 ± 6.9 | 74.0 ± 2.5 | 100.0 | 53.6 | 53.0 | 140.1 | 246.5 | 7,098 |
| E2 Hetero-Depth MoE | **96.5 ± 4.6** | 72.6 ± 1.4 | 100.0 | 48.2 | 52.5 | 139.1 | 258.4 | 7,262 |
| C1+E2 Loop+Hetero | 89.7 ± 1.2 | 73.5 ± 2.8 | 100.0 | 52.9 | 52.8 | 86.1 | 140.0 | 8,056 |
| C2 MoE++ (100M tok) | 95.4 ± 6.5 | 74.3 ± 2.8 | 100.0 | 58.0 | 49.4 | **184.5** | 324.5 | 6,475 |
| D1 Block Early-Exit | 92.7 ± 5.0 | 74.9 ± 5.1 | 100.0 | 55.8 | 54.9 | 92.2 | 135.7 | 6,994 |
| D3 2D Width+Depth | 87.4 ± 2.0 | 72.9 ± 4.8 | 100.0 | 55.8 | 47.7 | 80.6 | 121.9 | 7,229 |
| E3a Annealed Depth | 88.2 ± 2.3 | 68.7 ± 1.8 | 100.0 | 45.1 | 41.0 | 138.2 | 327.0 | 10,836 |
| D2-PerSeq Width | 91.7 ± 3.5 | 67.6 ± 3.1 | 100.0 | 40.2 | 38.6 | 138.0 | 242.0 | 6,828 |

---

## 6. Mechanistic Diagnostics and Ablations

![Figure 4: Mechanistic Diagnostics](figures/fig4_mechanistic_diagnostics.png)

*Figure 4: (a) Scaling crossover between 2.6 PF (~20M tokens) and 12.97 PF; (b) within-domain Spearman $\rho$ showing genuine System 1/2 emerges only in D1; (c) per-pass step histogram exposing bimodal collapse in D2-PerSeq.*

- **20M→30M False-Positive Crossover**: All 6 reallocation models beat `C0` at 2.6 PF (~20M tokens) yet flip permanently worse past 30M tokens (`0/3` seeds won at 100M tokens).
- **Phase 1 Controls (24M Tokens, 14 Models)**: `C0-scaled-0.5` (`4.2926` vs. `C0 4.2819`) rules out LoopTitan residual-scale confounds; `E2` beats random-depth `E2-Rand` (`4.2411` vs. `4.3265`) at 24M tokens yet still loses to `C0/C1` at 100M; `E3a` collapses to `[1,1,1,1,1,1,1,1]` in `3/3` seeds; free ACT (`E4`) runs genuinely active deep steps (`rel_delta` 0.10–0.49) but incurs 7×–15× GPU slowdown (`26.3k–71.9k` tok/s) while losing to `C1`.
- **Whole-Block Early Exit (`D1`) Paradox**: `D1` is the *only* model learning consistent positive within-domain Spearman $\rho$ across all 3 seeds (`+0.242 Zh / +0.290 En / +0.170 Math`, `Hard20 depth 2.36` vs. `Easy50 1.82`), yet loses NLL across every bucket (`Easy50 +0.036`, `Mid30 +0.064`, `Hard20 +0.034`) due to Jensen's inequality on a 4-layer shallow floor, stale Loop-1 KV caches, and irreducible aleatoric entropy in LM hard tokens.
- **Dynamic Width Autopsy (`D2` vs. `D2-PerSeq`)**: Global thresholding (`D2`) causes `Val-FastSlow` (`3.77` experts/tok) to starve `Val-Zh` (`1.63`), whereas enforcing exact per-sequence Top-$2T$ quotas (`D2-PerSeq`) eliminates cross-domain hoarding (`2.00` everywhere) but triggers extreme bimodal collapse (`63.1%` tokens starved at 0 experts, `30.4%` crammed at 6 experts; Val Loss `3.1390`).

---

## 7. Limitations, Optimization Dynamics, and Future Work

1. **LR-Horizon / Integrated LR ($\sum\mathrm{LR}$) Sensitivity**: Comparing identical `c2_moe_pp` architectures trained for 3,051 steps (100M tokens) vs. 3,690 steps (12.97 PF) at fixed peak `lr = 6e-4` shows that the longer cosine horizon accumulates higher $\sum\mathrm{LR}$ by 100M tokens (`3.0291` vs. `3.0564`). Even under the identical short 3,051-step horizon, however, `C2` already leads `C1` by `-0.0627` nats at 6.5 PF (`3.2005` vs. `3.2632`), confirming a genuine architectural Skip-to-Scale gain. Per-architecture peak-LR sweeps and Warmup-Stable-Decay (WSD) schedules are natural follow-ups at 1B+ scale.
2. **Depth & Scale**: At 41M parameters and 6 effective layers, whole-block early exit (`D1`) hits a steep 4-layer floor; evaluating `D1` and **Fast-Slow Loop-MoE** on 24–64 layer models remains important future work.

---

## 8. Conclusion

Across 50 controlled runs and 19 parameter-matched MoE architectures, we investigated how to implement fast and slow thinking effectively in neural language models. In-place adaptive compute reallocation within a fixed token budget consistently fails to beat uniform baselines past a 20M→30M scaling crossover. By contrast, **Fast-Slow Loop-MoE** decouples fast thinking (zero-compute skip routing) from slow deliberation (whole-block iterative looping) to convert skipped FFN FLOPs directly into `+22.4%` more training data and updates, sweeping all 11 rivals across 3 seeds in validation loss (`2.9916 ± 0.0010`; paired $p=0.015$ vs. `C1`, $p=0.0015$ vs. `C0`), multi-step slow reasoning (`79.6 ± 3.0%`; `70.5%` multi-step arithmetic), and memory footprint (`6,401 MB` peak VRAM).

## Code Availability

All training scripts, 19-architecture implementations, dataset streaming scripts, exported CSV/JSON benchmarks, and single-command figure generators are publicly available at https://github.com/JoeyMonki/Fast-and-Slow-Thinking-in-AI.

---

## References

1. Sangmin Bae, Yujin Kim, Reza Bayat, Sungnyun Kim, Jiyoun Ha, Tal Schuster, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Aaron Courville, and Se-Young Yun. *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation*. NeurIPS, 2025. https://arxiv.org/abs/2507.10524
2. Wenkai Chen, Tianshu Li, Wenyong Huang, Yichun Yin, Lifeng Shang, and Chengwei Qin. *LoopMoE: Unifying Iterative Computation with Mixture-of-Experts for Language Modeling*. arXiv:2606.04438, 2026. https://arxiv.org/abs/2606.04438
3. Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Lukasz Kaiser. *Universal Transformers*. ICLR, 2019. https://arxiv.org/abs/1807.03819
4. William Fedus, Barret Zoph, and Noam Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR 23(120):1–39, 2022. https://arxiv.org/abs/2101.03961
5. Alex Graves. *Adaptive Computation Time for Recurrent Neural Networks*. arXiv:1603.08983, 2016. https://arxiv.org/abs/1603.08983
6. Di He, Pengxiang Li, Da Chang, Qingyan Meng, Lu Yin, and Shiwei Liu. *Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts*. arXiv:2610.01153, 2026. https://arxiv.org/abs/2610.01153
7. Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, et al. *Training Compute-Optimal Large Language Models*. NeurIPS, 2022. https://arxiv.org/abs/2203.15556
8. Peng Jin, Bo Zhu, Li Yuan, and Shuicheng Yan. *MoE++: Accelerating Mixture-of-Experts Methods with Zero-Computation Experts*. ICLR, 2025. https://arxiv.org/abs/2410.07348
9. Daniel Kahneman. *Thinking, Fast and Slow*. Farrar, Straus and Giroux, 2011.
10. Guilherme Penedo, Hynek Kydlicek, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*. NeurIPS Datasets & Benchmarks, 2024. https://arxiv.org/abs/2406.17557
11. David Raposo, Sam Ritter, Blake Richards, Timothy Lillicrap, Peter Conway Humphreys, and Adam Santoro. *Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models*. arXiv:2404.02258, 2024. https://arxiv.org/abs/2404.02258
12. Noam Shazeer. *GLU Variants Improve Transformer*. arXiv:2002.05202, 2020. https://arxiv.org/abs/2002.05202
13. Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. ICLR, 2017. https://arxiv.org/abs/1701.06538
14. Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing 568:127063, 2024. https://arxiv.org/abs/2104.09864
15. Zichen Tian, Yudong Lu, Xuansheng Wu, Na Zou, Xia Hu, Guanchu Wang, and Qianru Sun. *LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?*. arXiv:2611.34821, 2026. https://arxiv.org/abs/2611.34821
16. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. *Attention Is All You Need*. NeurIPS, 2017. https://arxiv.org/abs/1706.03762
17. An Wang, Xingwu Sun, Ruobing Xie, Shuaipeng Li, Jiaqi Zhu, Zhen Yang, Pinxue Zhao, Weidong Han, Zhanhui Kang, Di Wang, Naoaki Okazaki, and Cheng-Zhong Xu. *HMoE: Heterogeneous Mixture of Experts for Language Modeling*. EMNLP, 2025. https://arxiv.org/abs/2408.10681
18. Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*. arXiv:2408.15664, 2024. https://arxiv.org/abs/2408.15664
19. Zihan Wang, Rui Pan, Jiarui Yao, Robert Csordas, Linjie Li, Lu Yin, Jiajun Wu, Tong Zhang, Manling Li, and Shiwei Liu. *Chain-of-Experts: Unlocking the Communication Power of Mixture-of-Experts Models*. arXiv:2506.18945, 2025. https://arxiv.org/abs/2506.18945
20. Biao Zhang and Rico Sennrich. *Root Mean Square Layer Normalization*. NeurIPS, 2019. https://arxiv.org/abs/1910.07467
