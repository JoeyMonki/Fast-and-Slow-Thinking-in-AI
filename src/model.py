"""
Spectrum-Loop MoE: Unified model suite for strict parameter-matched & FLOPs-matched experiments.

Supported architectures (`ModelConfig.arch`):
- c0_vanilla_moe      : Standard MoE (8 real 1-loop experts/layer, Top-2 => 2.0 FFN steps/token).
- c1_block_loop       : Whole-block fixed Loop-MoE (Q1 control: 2 physical core layers looped 2x = 4 passes,
                        16 real experts/physical layer => exact same 32 core experts & 2.0 FFN steps/token,
                        with LoopMoE Iter-Norm + LOOM per-loop router & input anchor).
- c2_moe_pp           : MoE++ skip-only control (8 real 1-loop experts + 8 zero-slots, Top-2 => 1.0x FFN steps).
- e2_hetero_intra     : Q2 main (Intra-expert fixed heterogeneous depth pool):
                        8 real experts with fixed depths [1,1,1,1,2,2,4,4] + 8 zero-slots (0 params, 0 FLOPs),
                        Top-2 => exact 8 real experts & exact 2.0 FFN steps/token; per-token range {0..8}.
- e2_hetero_rand      : Airtight falsification control (E2-R):
                        8 real experts with learned Top-2 semantic routing (identical to C0),
                        but loop count per pick is randomly drawn from {0,1,2,4} with probs [0.5, 0.25, 0.125, 0.125]
                        (exact same depth histogram & 2.0x FLOPs, zero difficulty-depth correlation).
- e3a_learnable_depth : Q3a (Per-expert learnable depth via annealed ST Gumbel-Softmax + budget loss,
                        then frozen to discrete depths after `anneal_frac` of training).
- e3b_dynamic_intra   : Q3b-Intra (Token-level progressive early-exit inside a chosen single expert,
                        depths {0,1,2,4,8}, capacity-controlled exact 2.0 FFN steps/token, real matmul skipping).
- e3b_dynamic_inter   : Q3b-Inter (Adaptive-Depth Chain-of-Experts: token-level progressive early-exit
                        with per-step re-routing across the 8 experts, depths {0,1,2,4,8}, exact 2.0 FFN steps/token).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    arch: str = "c0_vanilla_moe"
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 6                 # Layer 0 (prelude) + 4 core MoE layers + Layer 5 (coda)
    n_heads: int = 6                  # head_dim = 64
    d_ff: int = 768                   # Per-expert SwiGLU hidden dim
    d_ff_dense: int = 1536            # Prelude/Coda dense SwiGLU hidden dim (= 2 * d_ff, matches Top-2 active FLOPs)
    n_real_experts: int = 8           # Physical SwiGLU experts per core MoE layer
    top_k: int = 2
    max_seq_len: int = 512
    dropout: float = 0.0
    # Heterogeneous depth pool for E2 (8 real experts + 8 zero slots => mean 1.0/pick => 2.0/token for Top-2)
    hetero_real_depths: Tuple[int, ...] = (1, 1, 1, 1, 2, 2, 4, 4)
    hetero_zero_slots: int = 8
    # Deep expert stabilization & symmetry breaking
    step_lora_rank: int = 0           # Optional tiny per-step LoRA rank (e.g. 0 or 8)
    input_anchor_init: float = 0.1    # Initial beta for x re-injection in deep loops
    c0_resid_scale: float = 1.0       # Optional residual scale control for LoopTitan check
    # Auxiliary losses
    aux_balance_coef: float = 0.01
    budget_loss_coef: float = 0.05
    target_ffn_steps: float = 2.0
    # Dynamic early-exit (E3b) progressive survival ratios for stages [1, 2, 3..4]
    # Exit distribution: 25%@0, 25%@1, 12.5%@2, 37.5%@4 => exact 2.00 FFN steps/token (matches max_depth=4 of E2/E3a)
    early_exit_survive: Tuple[float, ...] = (0.75, 0.50, 0.375)
    # Learnable depth (E3a)
    e3a_candidates: Tuple[int, ...] = (0, 1, 2, 4)
    e3a_temp: float = 1.5
    e3a_hard_frozen: bool = False
    # Free-ACT MoE (E4): arbitrary integer steps in [0, act_max_steps] with no fixed {1,2,4} buckets
    act_max_steps: int = 16
    act_eps: float = 0.01
    act_ponder_lambda: float = 0.01
    act_auto_lambda: bool = True
    act_halt_bias_init: float = -1.5


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(orig_dtype) * self.weight


def _build_rope_cache(max_seq_len: int, head_dim: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, theta)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        cos, sin = _build_rope_cache(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), self.rope_cos, self.rope_sin)
        k = _apply_rope(k.transpose(1, 2), self.rope_cos, self.rope_sin)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)

    def forward_with_kv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full causal self-attention returning (out, k_rope, v) for Hybrid KV caching."""
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), self.rope_cos, self.rope_sin)
        k = _apply_rope(k.transpose(1, 2), self.rope_cos, self.rope_sin)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), k, v

    def forward_sparse_hybrid_kv(
        self,
        x_act: torch.Tensor,
        pos_idx: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sparse Hybrid-KV Causal Attention for active tokens only:
        - x_act  : [B, M, C] active tokens (M <= T)
        - pos_idx: [B, M] original token indices in 0..T-1
        - k_cache, v_cache: [B, H, T, D] KV from previous loop (reused read-only for exited tokens!)
        Updates k_cache/v_cache at pos_idx with fresh K/V from x_act, attends strictly causally to 0..T-1.
        """
        B, M, C = x_act.shape
        T = k_cache.size(2)
        qkv = self.qkv(x_act).view(B, M, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        # Apply exact original-position RoPE for active tokens
        cos = self.rope_cos[pos_idx].unsqueeze(1).to(q.dtype)  # [B, 1, M, D/2]
        sin = self.rope_sin[pos_idx].unsqueeze(1).to(q.dtype)

        def _rope_pos(t: torch.Tensor) -> torch.Tensor:
            t1, t2 = t[..., ::2], t[..., 1::2]
            return torch.stack((t1 * cos - t2 * sin, t1 * sin + t2 * cos), dim=-1).flatten(-2)

        q = _rope_pos(q.transpose(1, 2))  # [B, H, M, D]
        k = _rope_pos(k.transpose(1, 2))
        v = v.transpose(1, 2)

        # Scatter fresh active K/V into cloned cache (exited tokens keep prior-loop KV with zero recompute!)
        idx_exp = pos_idx.unsqueeze(1).unsqueeze(-1).expand(B, self.n_heads, M, self.head_dim)
        k_hyb = k_cache.scatter(2, idx_exp, k.to(k_cache.dtype))
        v_hyb = v_cache.scatter(2, idx_exp, v.to(v_cache.dtype))

        # Exact causal mask: key position <= query original position
        key_pos = torch.arange(T, device=x_act.device).view(1, 1, 1, T)
        causal_mask = key_pos <= pos_idx.view(B, 1, M, 1)

        y = F.scaled_dot_product_attention(
            q, k_hyb, v_hyb,
            attn_mask=causal_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, M, C)
        return self.proj(y), k_hyb, v_hyb


class SwiGLUExpert(nn.Module):
    """Single SwiGLU FFN expert: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class RecurrentExpertWrapper(nn.Module):
    """
    Wraps one shared SwiGLUExpert so it can execute 1..max_steps iterations cleanly
    with per-step RMSNorm, learned residual scaling alpha_t, input anchor re-injection beta_t,
    and optional lightweight per-step LoRA to break weight-sharing symmetry.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        max_steps: int,
        input_anchor_init: float = 0.1,
        step_lora_rank: int = 0,
    ):
        super().__init__()
        self.max_steps = max_steps
        self.expert = SwiGLUExpert(d_model, d_ff)
        self.step_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(max_steps)])
        init_alpha = 1.0 / math.sqrt(max(1, max_steps))
        self.alpha = nn.Parameter(torch.full((max_steps,), init_alpha))
        self.beta = nn.Parameter(torch.full((max_steps,), input_anchor_init))
        self.step_lora_rank = step_lora_rank
        if step_lora_rank > 0 and max_steps > 1:
            self.lora_a = nn.ParameterList([
                nn.Parameter(torch.randn(d_model, step_lora_rank) * (1.0 / math.sqrt(d_model)))
                for _ in range(max_steps)
            ])
            self.lora_b = nn.ParameterList([
                nn.Parameter(torch.zeros(step_lora_rank, d_model))
                for _ in range(max_steps)
            ])
        else:
            self.lora_a = None
            self.lora_b = None

    def single_step(
        self,
        h: torch.Tensor,
        x_anchor: torch.Tensor,
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = h if step_idx == 0 else (h + self.beta[step_idx] * x_anchor)
        normed = self.step_norms[step_idx](inp)
        upd = self.expert(normed)
        if self.lora_a is not None:
            upd = upd + (normed @ self.lora_a[step_idx]) @ self.lora_b[step_idx]
        step_delta = self.alpha[step_idx] * upd
        return h + step_delta, step_delta

    def forward_n_steps(
        self,
        x: torch.Tensor,
        n_steps: int,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, List[float]]]]:
        """Execute exact `n_steps` iterations and return total delta (h - x)."""
        if n_steps <= 0 or x.numel() == 0:
            return torch.zeros_like(x), None
        h = x
        diag = {"rel_delta": [], "cos_sim": [], "norm": []} if collect_diag else None
        for t in range(n_steps):
            h_prev = h
            h, step_delta = self.single_step(h_prev, x, t)
            if collect_diag:
                with torch.no_grad():
                    prev_n = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                    del_n = step_delta.float().norm(dim=-1)
                    cos = F.cosine_similarity(h.float(), h_prev.float(), dim=-1)
                    diag["rel_delta"].append((del_n / prev_n).mean().item())
                    diag["cos_sim"].append(cos.mean().item())
                    diag["norm"].append(h.float().norm(dim=-1).mean().item())
        return h - x, diag


def _switch_balance_loss(probs: torch.Tensor, topk_idx: torch.Tensor, n_slots: int) -> torch.Tensor:
    """Standard Switch Transformer load balancing loss over `n_slots`."""
    # probs: [N, S], topk_idx: [N, K]
    N = probs.size(0)
    if N == 0:
        return probs.new_tensor(0.0)
    one_hot = F.one_hot(topk_idx, num_classes=n_slots).float()  # [N, K, S]
    f = one_hot.mean(dim=(0, 1))                                # fraction of picks per slot
    P = probs.mean(dim=0)                                       # mean router prob per slot
    return n_slots * torch.sum(f * P)


def _router_entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1).mean()


class SpectrumMoELayer(nn.Module):
    """
    Unified MoE FFN layer implementing:
      - c0_vanilla_moe
      - c2_moe_pp
      - e2_hetero_intra
      - e2_hetero_rand
      - e3a_learnable_depth
      - e3b_dynamic_intra
      - e3b_dynamic_inter
    Returns (delta_y, aux_loss, layer_stats) where `layer_stats` includes per-token executed FFN steps.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.arch = cfg.arch
        self.d_model = cfg.d_model
        self.n_real = cfg.n_real_experts
        self.top_k = cfg.top_k

        if self.arch == "c0_vanilla_moe":
            self.n_slots = self.n_real
            self.slot_depths = [1] * self.n_real
            self.router = nn.Linear(cfg.d_model, self.n_slots, bias=False)
            self.experts = nn.ModuleList([
                RecurrentExpertWrapper(cfg.d_model, cfg.d_ff, 1, cfg.input_anchor_init, 0)
                for _ in range(self.n_real)
            ])
            # Match standard C0 init (alpha=c0_resid_scale)
            for ex in self.experts:
                nn.init.constant_(ex.alpha, cfg.c0_resid_scale)

        elif self.arch == "c2_moe_pp":
            self.n_slots = self.n_real + cfg.hetero_zero_slots
            self.slot_depths = [1] * self.n_real + [0] * cfg.hetero_zero_slots
            self.router = nn.Linear(cfg.d_model, self.n_slots, bias=False)
            self.experts = nn.ModuleList([
                RecurrentExpertWrapper(cfg.d_model, cfg.d_ff, 1, cfg.input_anchor_init, 0)
                for _ in range(self.n_real)
            ])

        elif self.arch == "e2_hetero_intra":
            assert len(cfg.hetero_real_depths) == self.n_real
            self.n_slots = self.n_real + cfg.hetero_zero_slots
            self.slot_depths = list(cfg.hetero_real_depths) + [0] * cfg.hetero_zero_slots
            self.router = nn.Linear(cfg.d_model, self.n_slots, bias=False)
            # Aux-Loss-Free (DeepSeek-V3 style) dynamic biases to lock exact 2.0x budget & prevent dead experts
            self.register_buffer("slot_bias", torch.zeros(self.n_slots))
            self.register_buffer("cost_bias", torch.tensor(0.0))
            self.experts = nn.ModuleList([
                RecurrentExpertWrapper(
                    cfg.d_model, cfg.d_ff, max(1, d),
                    cfg.input_anchor_init, cfg.step_lora_rank,
                )
                for d in cfg.hetero_real_depths
            ])

        elif self.arch == "e2_hetero_rand":
            # Learned Top-2 semantic routing over the 8 real experts, random depth draw {0,1,2,4}
            # with exact probabilities [0.5, 0.25, 0.125, 0.125] => mean 1.0/pick => exact 2.0/token!
            self.n_slots = self.n_real
            self.router = nn.Linear(cfg.d_model, self.n_real, bias=False)
            self.experts = nn.ModuleList([
                RecurrentExpertWrapper(
                    cfg.d_model, cfg.d_ff, 4,
                    cfg.input_anchor_init, cfg.step_lora_rank,
                )
                for _ in range(self.n_real)
            ])

        elif self.arch == "e3a_learnable_depth":
            # 16 routing slots: 8 real experts (each learns depth in {0,1,2,4}) + 8 zero slots
            # Wait: to let ALL 8 real experts freely learn depths in {1,2,4} while 8 zero slots stay 0
            # (or let all 16 slots learn; simpler & exact same 8 real experts => each real expert learns in {0,1,2,4}
            # AND we keep 8 zero slots OR we let 8 real experts learn in {0,1,2,4} with 8 zero slots so total slots=16)
            self.n_slots = self.n_real + cfg.hetero_zero_slots
            self.candidates = list(cfg.e3a_candidates)  # (0, 1, 2, 4)
            self.max_cand = max(self.candidates)
            self.router = nn.Linear(cfg.d_model, self.n_slots, bias=False)
            self.experts = nn.ModuleList([
                RecurrentExpertWrapper(
                    cfg.d_model, cfg.d_ff, self.max_cand,
                    cfg.input_anchor_init, cfg.step_lora_rank,
                )
                for _ in range(self.n_real)
            ])
            # Per-expert learnable depth logits (initialized mildly skewed toward 1..4 so mean ~ 2.0)
            init_logits = torch.zeros(self.n_real, len(self.candidates))
            if len(self.candidates) == 4:
                init_logits[:, 0] = -1.0  # slight preference away from making real experts dead 0
                init_logits[:, 1] = 0.4
                init_logits[:, 2] = 0.2
                init_logits[:, 3] = 0.2
            self.depth_logits = nn.Parameter(init_logits)
            self.register_buffer("frozen_depths", torch.tensor(cfg.hetero_real_depths, dtype=torch.long))
            self.register_buffer("slot_bias", torch.zeros(self.n_slots))
            self.register_buffer("cost_bias", torch.tensor(0.0))
            self.register_buffer("is_frozen_buf", torch.tensor(bool(cfg.e3a_hard_frozen), dtype=torch.bool))
            self.temp = cfg.e3a_temp

        elif self.arch in ("e3b_dynamic_intra", "e3b_dynamic_inter"):
            # Progressive Early-Exit over 3 depth stages:
            # Stage 0 -> step 1 (1 step), Stage 1 -> step 2 (1 step), Stage 2 -> steps 3..4 (2 steps).
            # Survival ratios: (0.75, 0.50, 0.375) => exact 2.00 FFN steps/token!
            self.stage_step_ranges = [(0, 1), (1, 2), (2, 4)]
            self.survive_ratios = list(cfg.early_exit_survive)
            self.max_steps = 4
            self.gate_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(3)])
            self.exit_gates = nn.ModuleList([nn.Linear(cfg.d_model, 1, bias=True) for _ in range(3)])
            self.register_buffer("ema_thresholds", torch.zeros(3))
            self.register_buffer("ema_initialized", torch.zeros(3, dtype=torch.bool))
            if self.arch == "e3b_dynamic_intra":
                # Pick 1 expert at entry, stay inside that expert for all active steps
                self.entry_router = nn.Linear(cfg.d_model, self.n_real, bias=False)
                self.experts = nn.ModuleList([
                    RecurrentExpertWrapper(
                        cfg.d_model, cfg.d_ff, self.max_steps,
                        cfg.input_anchor_init, cfg.step_lora_rank,
                    )
                    for _ in range(self.n_real)
                ])
            else:
                # Adaptive CoE: re-route among the 8 experts at each step t=0..3
                self.step_routers = nn.ModuleList([
                    nn.Linear(cfg.d_model, self.n_real, bias=False) for _ in range(self.max_steps)
                ])
                self.step_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.max_steps)])
                self.experts = nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.max_steps if False else self.n_real)])
                self.alpha = nn.Parameter(torch.full((self.max_steps,), 1.0 / math.sqrt(4.0)))
                self.beta = nn.Parameter(torch.full((self.max_steps,), cfg.input_anchor_init))

        elif self.arch in ("e4_act_intra_auto", "e4_act_intra_free", "e4_act_inter_auto", "e4_act_inter_v2"):
            self.max_steps = 8 if self.arch == "e4_act_inter_v2" else cfg.act_max_steps
            self.act_thresh = 1.0 - cfg.act_eps
            self.auto_lambda = (self.arch != "e4_act_intra_free") and cfg.act_auto_lambda
            self.register_buffer("ponder_lambda", torch.tensor(float(cfg.act_ponder_lambda)))
            self.ponder_warmup_scale = 1.0  # Updated linearly 0 -> 1 over warmup in train.py

            if self.arch in ("e4_act_intra_auto", "e4_act_intra_free"):
                # 8 completely symmetric experts; each expert has its OWN dedicated halt head
                # so experts can spontaneously specialize into fast vs slow experts!
                self.entry_router = nn.Linear(cfg.d_model, self.n_real, bias=False)
                self.register_buffer("slot_bias", torch.zeros(self.n_real))
                self.experts = nn.ModuleList([
                    RecurrentExpertWrapper(
                        cfg.d_model, cfg.d_ff, self.max_steps,
                        cfg.input_anchor_init, cfg.step_lora_rank,
                    )
                    for _ in range(self.n_real)
                ])
                # Initialize alpha gently for deeper potential loops (~1/sqrt(4)=0.5)
                for ex in self.experts:
                    nn.init.constant_(ex.alpha, 0.5)
                self.halt_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.n_real)])
                self.halt_heads = nn.ModuleList([nn.Linear(cfg.d_model, 1, bias=True) for _ in range(self.n_real)])
                for hh in self.halt_heads:
                    nn.init.constant_(hh.bias, cfg.act_halt_bias_init)
            elif self.arch == "e4_act_inter_v2":
                # Step 1 router includes 8 real experts + 4 zero-compute slots (true 0-step skip!)
                # Steps 2..8 re-route freely across the 8 real experts with ACT halting governed by ONE unified ponder_lambda
                self.n_zero_v2 = 4
                self.n_step0_slots = self.n_real + self.n_zero_v2
                self.step_routers = nn.ModuleList(
                    [nn.Linear(cfg.d_model, self.n_step0_slots, bias=False)]
                    + [nn.Linear(cfg.d_model, self.n_real, bias=False) for _ in range(self.max_steps - 1)]
                )
                self.register_buffer("step0_slot_bias", torch.zeros(self.n_step0_slots))
                self.step_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.max_steps)])
                self.experts = nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_real)])
                self.alpha = nn.Parameter(torch.full((self.max_steps,), 0.55))
                self.beta = nn.Parameter(torch.full((self.max_steps,), cfg.input_anchor_init))
                self.halt_norm = RMSNorm(cfg.d_model)
                self.halt_head = nn.Linear(cfg.d_model, 1, bias=True)
                nn.init.constant_(self.halt_head.bias, -1.2)
            else:
                # e4_act_inter_auto: Free-ACT Adaptive Chain-of-Experts (re-route across 8 experts every step)
                self.step_routers = nn.ModuleList([
                    nn.Linear(cfg.d_model, self.n_real, bias=False) for _ in range(self.max_steps)
                ])
                self.step_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.max_steps)])
                self.experts = nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_real)])
                self.alpha = nn.Parameter(torch.full((self.max_steps,), 0.5))
                self.beta = nn.Parameter(torch.full((self.max_steps,), cfg.input_anchor_init))
                self.halt_norm = RMSNorm(cfg.d_model)
                self.halt_head = nn.Linear(cfg.d_model, 1, bias=True)
                nn.init.constant_(self.halt_head.bias, cfg.act_halt_bias_init)
        else:
            raise ValueError(f"Unsupported arch for SpectrumMoELayer: {self.arch}")

    def freeze_e3a_depths(self) -> List[int]:
        """Freeze learned expert depths for E3a after the annealing search phase."""
        assert self.arch == "e3a_learnable_depth"
        with torch.no_grad():
            best = self.depth_logits.argmax(dim=-1)
            cand_t = torch.tensor(self.candidates, device=best.device)
            self.frozen_depths.copy_(cand_t[best])
            self.is_frozen_buf.fill_(True)
        return self.frozen_depths.tolist()

    def _forward_slot_routed(
        self,
        x_flat: torch.Tensor,
        depths_per_slot: List[int],
        collect_diag: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Shared real-skipping Top-K dispatch for C0, C2, E2-Intra, and frozen E3a."""
        N, D = x_flat.shape
        logits = self.router(x_flat).float()
        depths_t = torch.tensor(depths_per_slot, device=x_flat.device, dtype=torch.float32)

        # Apply Aux-Loss-Free biases in LOGIT space (proper scale ~O(1), zero-centered) while keeping unbiased probs for weights
        if hasattr(self, "slot_bias") and hasattr(self, "cost_bias"):
            sel_logits = logits + self.slot_bias.unsqueeze(0) - self.cost_bias * (depths_t.unsqueeze(0) - 1.0)
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            _, topk_idx = torch.topk(sel_logits, k=self.top_k, dim=-1)
            topk_vals = probs.gather(-1, topk_idx)
        else:
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)

        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x_flat.dtype)

        bal_loss = _switch_balance_loss(probs, topk_idx, self.n_slots)

        # Exact discrete FFN steps executed per token
        token_steps = depths_t[topk_idx].sum(dim=-1)  # [N]

        # Smooth proportional Aux-Loss-Free update in logit space (stable, non-oscillating, locks exact 2.0x)
        if self.training and hasattr(self, "slot_bias") and hasattr(self, "cost_bias"):
            with torch.no_grad():
                one_hot = F.one_hot(topk_idx, num_classes=self.n_slots).float()
                slot_frac = one_hot.mean(dim=(0, 1))
                # Gentle zero-centered load protection against dead experts
                target_frac = 1.0 / self.n_slots
                self.slot_bias.add_(0.05 * (target_frac - slot_frac))
                self.slot_bias.sub_(self.slot_bias.mean()).clamp_(-1.5, 1.5)
                # Proportional budget lock onto target_ffn_steps (2.0)
                step_err = token_steps.mean() - self.cfg.target_ffn_steps
                self.cost_bias.add_(0.02 * torch.clamp(step_err, -1.0, 1.0)).clamp_(-2.0, 2.0)

        # Keep NTP gradients clean: rely on Aux-Loss-Free bias for E2-Intra, gentle Switch balance for all
        aux_loss = self.cfg.aux_balance_coef * bal_loss

        # Real sparse dispatch: ONLY iterate over real experts 0..n_real-1; 0-loop slots do ZERO matmuls!
        out = torch.zeros_like(x_flat)
        inner_diags: List[Dict[str, List[float]]] = []
        for e_id in range(self.n_real):
            d = depths_per_slot[e_id]
            if d <= 0:
                continue
            mask = (topk_idx == e_id)  # [N, K]
            tok_idx, k_pos = mask.nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            x_e = x_flat.index_select(0, tok_idx)
            w_e = topk_weights[tok_idx, k_pos].unsqueeze(-1)
            delta_e, diag_e = self.experts[e_id].forward_n_steps(x_e, d, collect_diag=(collect_diag and d > 1))
            if diag_e is not None:
                inner_diags.append(diag_e)
            out.index_add_(0, tok_idx, (delta_e * w_e).to(out.dtype))

        stats: Dict[str, torch.Tensor] = {
            "token_steps": token_steps.detach(),
            "mean_steps": token_steps.mean().detach(),
            "router_entropy": _router_entropy(probs).detach(),
            "bal_loss": bal_loss.detach(),
        }
        if collect_diag and inner_diags:
            max_s = max(len(d["rel_delta"]) for d in inner_diags)
            stats["inner_rel_delta"] = torch.tensor([
                sum(d["rel_delta"][s] for d in inner_diags if s < len(d["rel_delta"]))
                / sum(1 for d in inner_diags if s < len(d["rel_delta"]))
                for s in range(max_s)
            ])
            stats["inner_cos_sim"] = torch.tensor([
                sum(d["cos_sim"][s] for d in inner_diags if s < len(d["cos_sim"]))
                / sum(1 for d in inner_diags if s < len(d["cos_sim"]))
                for s in range(max_s)
            ])
            stats["inner_norm"] = torch.tensor([
                sum(d["norm"][s] for d in inner_diags if s < len(d["norm"]))
                / sum(1 for d in inner_diags if s < len(d["norm"]))
                for s in range(max_s)
            ])
        return out, aux_loss, stats

    def _forward_e2_rand(
        self,
        x_flat: torch.Tensor,
        collect_diag: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Learned semantic Top-2 routing over 8 real experts, with random depth per pick matching E2's histogram."""
        N, D = x_flat.shape
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x_flat.dtype)
        bal_loss = _switch_balance_loss(probs, topk_idx, self.n_real)
        aux_loss = self.cfg.aux_balance_coef * bal_loss

        # Draw random depths in {0, 1, 2, 4} with probs [0.5, 0.25, 0.125, 0.125] => exact mean 1.0/pick => 2.0/token
        u = torch.rand(N, self.top_k, device=x_flat.device)
        rand_depths = torch.zeros(N, self.top_k, dtype=torch.long, device=x_flat.device)
        rand_depths = torch.where(u >= 0.5, torch.ones_like(rand_depths), rand_depths)
        rand_depths = torch.where(u >= 0.75, torch.full_like(rand_depths, 2), rand_depths)
        rand_depths = torch.where(u >= 0.875, torch.full_like(rand_depths, 4), rand_depths)
        token_steps = rand_depths.float().sum(dim=-1)

        out = torch.zeros_like(x_flat)
        for e_id in range(self.n_real):
            e_mask = (topk_idx == e_id)
            if not e_mask.any():
                continue
            for d in (1, 2, 4):
                mask = e_mask & (rand_depths == d)
                tok_idx, k_pos = mask.nonzero(as_tuple=True)
                if tok_idx.numel() == 0:
                    continue
                x_e = x_flat.index_select(0, tok_idx)
                w_e = topk_weights[tok_idx, k_pos].unsqueeze(-1)
                delta_e, _ = self.experts[e_id].forward_n_steps(x_e, d, collect_diag=False)
                out.index_add_(0, tok_idx, (delta_e * w_e).to(out.dtype))

        stats = {
            "token_steps": token_steps.detach(),
            "mean_steps": token_steps.mean().detach(),
            "router_entropy": _router_entropy(probs).detach(),
            "bal_loss": bal_loss.detach(),
        }
        return out, aux_loss, stats

    def _forward_e3a(
        self,
        x_flat: torch.Tensor,
        collect_diag: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if bool(self.is_frozen_buf.item()):
            depths_per_slot = self.frozen_depths.tolist() + [0] * self.cfg.hetero_zero_slots
            return self._forward_slot_routed(x_flat, depths_per_slot, collect_diag)

        # Soft annealed search phase using ST Gumbel-Softmax over candidate depths {0, 1, 2, 4}
        N, D = x_flat.shape
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x_flat.dtype)
        bal_loss = _switch_balance_loss(probs, topk_idx, self.n_slots)

        if self.training:
            depth_probs = F.gumbel_softmax(self.depth_logits, tau=self.temp, hard=False, dim=-1)
        else:
            depth_probs = F.softmax(self.depth_logits / max(self.temp, 0.1), dim=-1)

        cand_t = torch.tensor(self.candidates, device=x_flat.device, dtype=torch.float32)
        exp_expert_depths = (depth_probs * cand_t.unsqueeze(0)).sum(dim=-1)  # [n_real]
        all_slot_depths = torch.cat([
            exp_expert_depths,
            torch.zeros(self.cfg.hetero_zero_slots, device=x_flat.device, dtype=torch.float32),
        ])
        exp_steps = self.top_k * (probs * all_slot_depths.unsqueeze(0)).sum(dim=-1).mean()
        budget_loss = (exp_steps - self.cfg.target_ffn_steps).pow(2)
        aux_loss = self.cfg.aux_balance_coef * bal_loss + 0.5 * budget_loss

        out = torch.zeros_like(x_flat)
        for e_id in range(self.n_real):
            mask = (topk_idx == e_id)
            tok_idx, k_pos = mask.nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            x_e = x_flat.index_select(0, tok_idx)
            w_e = topk_weights[tok_idx, k_pos].unsqueeze(-1)
            # Compute intermediate deltas for candidate depths {0, 1, 2, 4}
            h = x_e
            cand_deltas = [torch.zeros_like(x_e)]
            for t in range(1, self.max_cand + 1):
                h, _ = self.experts[e_id].single_step(h, x_e, t - 1)
                if t in self.candidates:
                    cand_deltas.append(h - x_e)
            stacked = torch.stack(cand_deltas, dim=0)  # [C, M, D]
            dp = depth_probs[e_id].to(x_e.dtype).view(-1, 1, 1)
            delta_e = (dp * stacked).sum(dim=0)
            out.index_add_(0, tok_idx, (delta_e * w_e).to(out.dtype))

        token_steps = all_slot_depths[topk_idx].sum(dim=-1)
        stats = {
            "token_steps": token_steps.detach(),
            "mean_steps": token_steps.mean().detach(),
            "router_entropy": _router_entropy(probs).detach(),
            "bal_loss": bal_loss.detach(),
            "learned_depths": exp_expert_depths.detach(),
        }
        return out, aux_loss, stats

    def _select_active_tokens(
        self,
        scores: torch.Tensor,
        stage_idx: int,
        target_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Training: capacity-controlled Top-k selection (exact 2.00x FLOPs & real skipping)
        while tracking EMA cutoff threshold.
        Eval: uses the learned EMA threshold so individual easy/hard sentences can elastically
        allocate <2x or >2x depth without artificial batch-level coupling!
        """
        M = scores.size(0)
        if self.training or not bool(self.ema_initialized[stage_idx].item()):
            k = min(M, max(1, target_count))
            vals, idx = torch.topk(scores, k=k, dim=0, sorted=False)
            if self.training and k < M:
                cutoff = vals.min().detach()
                if not self.ema_initialized[stage_idx]:
                    self.ema_thresholds[stage_idx] = cutoff
                    self.ema_initialized[stage_idx] = True
                else:
                    self.ema_thresholds[stage_idx] = 0.94 * self.ema_thresholds[stage_idx] + 0.06 * cutoff
            gate_w = torch.sigmoid(vals)
            return idx, gate_w
        else:
            thresh = self.ema_thresholds[stage_idx]
            idx = (scores >= thresh).nonzero(as_tuple=True)[0]
            gate_w = torch.sigmoid(scores[idx])
            return idx, gate_w

    def _forward_e3b(
        self,
        x_flat: torch.Tensor,
        collect_diag: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Progressive Early-Exit dynamic depth (exact 2.00 FFN steps/token, real skipping!).
        - e3b_dynamic_intra: pick 1 expert at entry, loop inside that expert up to 8 steps.
        - e3b_dynamic_inter: re-route among the 8 experts at each active step (Adaptive CoE).
        """
        N, D = x_flat.shape
        device = x_flat.device
        active_global_idx = torch.arange(N, device=device)
        h_active = x_flat
        x_anchor_active = x_flat
        final_h = x_flat.clone()
        token_steps = torch.zeros(N, device=device, dtype=torch.float32)

        bal_losses: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        rel_deltas: List[float] = []
        cos_sims: List[float] = []
        norms: List[float] = []
        assigned_expert_active: Optional[torch.Tensor] = None
        assigned_weight_active: Optional[torch.Tensor] = None

        for stage_idx, ((s_start, s_end), survive_ratio) in enumerate(
            zip(self.stage_step_ranges, self.survive_ratios)
        ):
            target_k = int(round(N * survive_ratio))
            if active_global_idx.numel() == 0 or target_k <= 0:
                break
            gate_scores = self.exit_gates[stage_idx](self.gate_norms[stage_idx](h_active)).squeeze(-1)  # [M]
            sel_local, gate_w = self._select_active_tokens(gate_scores, stage_idx, target_k)

            # Commit exiting tokens (those not selected to continue) into final_h
            keep_mask = torch.zeros(active_global_idx.size(0), dtype=torch.bool, device=device)
            if sel_local.numel() > 0:
                keep_mask[sel_local] = True
            exit_local = (~keep_mask).nonzero(as_tuple=True)[0]
            if exit_local.numel() > 0:
                final_h.index_copy_(0, active_global_idx[exit_local], h_active[exit_local])

            if sel_local.numel() == 0:
                active_global_idx = active_global_idx[:0]
                break

            # Compact active tensors so skipped tokens do ZERO matrix multiplications!
            active_global_idx = active_global_idx[sel_local]
            h_active = h_active[sel_local]
            x_anchor_active = x_anchor_active[sel_local]
            gate_w = gate_w.to(h_active.dtype).unsqueeze(-1)  # [M_new, 1]

            if self.arch == "e3b_dynamic_intra":
                if stage_idx == 0:
                    # Route surviving tokens once to their chosen expert
                    r_logits = self.entry_router(h_active)
                    r_probs = F.softmax(r_logits, dim=-1, dtype=torch.float32)
                    r_val, r_idx = torch.topk(r_probs, k=1, dim=-1)
                    bal_losses.append(_switch_balance_loss(r_probs, r_idx, self.n_real))
                    entropies.append(_router_entropy(r_probs))
                    assigned_expert_active = r_idx.squeeze(-1)
                    assigned_weight_active = r_val.squeeze(-1).to(h_active.dtype).unsqueeze(-1)
                else:
                    assigned_expert_active = assigned_expert_active[sel_local]
                    assigned_weight_active = assigned_weight_active[sel_local]

                for t in range(s_start, s_end):
                    h_prev = h_active
                    h_next = h_active.clone()
                    step_scale = gate_w if t == s_start else 1.0
                    for e_id in range(self.n_real):
                        loc = (assigned_expert_active == e_id).nonzero(as_tuple=True)[0]
                        if loc.numel() == 0:
                            continue
                        h_e = h_active.index_select(0, loc)
                        xa_e = x_anchor_active.index_select(0, loc)
                        _, s_delta = self.experts[e_id].single_step(h_e, xa_e, t)
                        w_e = assigned_weight_active.index_select(0, loc)
                        if isinstance(step_scale, torch.Tensor):
                            w_e = w_e * step_scale.index_select(0, loc)
                        h_next.index_copy_(0, loc, (h_e + w_e * s_delta).to(h_next.dtype))
                    if collect_diag:
                        with torch.no_grad():
                            dn = (h_next - h_prev).float().norm(dim=-1)
                            pn = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                            rel_deltas.append((dn / pn).mean().item())
                            cos_sims.append(F.cosine_similarity(h_next.float(), h_prev.float(), dim=-1).mean().item())
                            norms.append(h_next.float().norm(dim=-1).mean().item())
                    h_active = h_next
                    token_steps[active_global_idx] += 1.0
            else:
                # e3b_dynamic_inter (Adaptive Chain-of-Experts): re-route across experts every step!
                for t in range(s_start, s_end):
                    h_prev = h_active
                    inp = h_active if t == 0 else (h_active + self.beta[t] * x_anchor_active)
                    normed = self.step_norms[t](inp)
                    r_logits = self.step_routers[t](normed)
                    r_probs = F.softmax(r_logits, dim=-1, dtype=torch.float32)
                    r_val, r_idx = torch.topk(r_probs, k=1, dim=-1)
                    bal_losses.append(_switch_balance_loss(r_probs, r_idx, self.n_real))
                    entropies.append(_router_entropy(r_probs))
                    exp_ids = r_idx.squeeze(-1)
                    exp_w = r_val.squeeze(-1).to(h_active.dtype).unsqueeze(-1)
                    if t == s_start:
                        exp_w = exp_w * gate_w

                    delta = torch.zeros_like(h_active)
                    for e_id in range(self.n_real):
                        loc = (exp_ids == e_id).nonzero(as_tuple=True)[0]
                        if loc.numel() == 0:
                            continue
                        d_e = self.experts[e_id](normed.index_select(0, loc))
                        delta.index_copy_(0, loc, (self.alpha[t] * exp_w.index_select(0, loc) * d_e).to(delta.dtype))
                    h_active = h_active + delta
                    if collect_diag:
                        with torch.no_grad():
                            dn = delta.float().norm(dim=-1)
                            pn = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                            rel_deltas.append((dn / pn).mean().item())
                            cos_sims.append(F.cosine_similarity(h_active.float(), h_prev.float(), dim=-1).mean().item())
                            norms.append(h_active.float().norm(dim=-1).mean().item())
                    token_steps[active_global_idx] += 1.0

        # Commit deepest surviving tokens
        if active_global_idx.numel() > 0:
            final_h.index_copy_(0, active_global_idx, h_active)

        mean_bal = torch.stack(bal_losses).mean() if bal_losses else x_flat.new_tensor(0.0)
        mean_ent = torch.stack(entropies).mean() if entropies else x_flat.new_tensor(0.0)
        aux_loss = self.cfg.aux_balance_coef * mean_bal
        stats: Dict[str, torch.Tensor] = {
            "token_steps": token_steps.detach(),
            "mean_steps": token_steps.mean().detach(),
            "router_entropy": mean_ent.detach(),
            "bal_loss": mean_bal.detach(),
        }
        if collect_diag and rel_deltas:
            stats["inner_rel_delta"] = torch.tensor(rel_deltas)
            stats["inner_cos_sim"] = torch.tensor(cos_sims)
            stats["inner_norm"] = torch.tensor(norms)
        return final_h - x_flat, aux_loss, stats

    def _forward_e4_act(
        self,
        x_flat: torch.Tensor,
        collect_diag: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        True Adaptive Computation Time (Graves 2016) extended cleanly to t=0..max_steps:
        - No fixed {0,1,2,4} buckets and no fixed capacity quotas.
        - Tokens can halt at t=0 (0 FFN matmuls) or any integer step 1..max_steps.
        - Active tensor compaction ensures halted tokens perform ZERO further matrix multiplications,
          and loop exits early as soon as all tokens halt.
        """
        N, D = x_flat.shape
        device = x_flat.device
        is_intra = self.arch in ("e4_act_intra_auto", "e4_act_intra_free")

        bal_losses: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        rel_deltas: List[float] = []
        cos_sims: List[float] = []
        norms: List[float] = []

        if is_intra:
            # Top-1 expert selection with gentle Aux-Loss-Free slot bias (prevents dead experts)
            r_logits = self.entry_router(x_flat).float()
            r_probs = F.softmax(r_logits, dim=-1, dtype=torch.float32)
            sel_logits = r_logits + self.slot_bias.unsqueeze(0)
            _, r_idx = torch.topk(sel_logits, k=1, dim=-1)
            r_val = r_probs.gather(-1, r_idx).squeeze(-1)  # [N]
            exp_ids_all = r_idx.squeeze(-1)                # [N]
            bal_losses.append(_switch_balance_loss(r_probs, r_idx, self.n_real))
            entropies.append(_router_entropy(r_probs))
            if self.training:
                with torch.no_grad():
                    slot_frac = F.one_hot(exp_ids_all, num_classes=self.n_real).float().mean(dim=0)
                    self.slot_bias.add_(0.05 * (1.0 / self.n_real - slot_frac))
                    self.slot_bias.sub_(self.slot_bias.mean()).clamp_(-1.5, 1.5)
            # Straight-through unity scale: forward magnitude = 1.0 (no 1/8 attenuation), exact gradient = d(r_val)
            route_st_all = (1.0 + (r_val - r_val.detach())).to(x_flat.dtype).unsqueeze(-1)
        else:
            exp_ids_all = None
            route_st_all = None

        def compute_halt_prob(h_cur: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
            if is_intra:
                p_out = torch.empty(h_cur.size(0), device=device, dtype=torch.float32)
                e_cur = exp_ids_all.index_select(0, g_idx)
                for e_id in range(self.n_real):
                    loc = (e_cur == e_id).nonzero(as_tuple=True)[0]
                    if loc.numel() == 0:
                        continue
                    logits_e = self.halt_heads[e_id](self.halt_norms[e_id](h_cur.index_select(0, loc))).squeeze(-1)
                    p_out.index_copy_(0, loc, torch.sigmoid(logits_e.float()))
                return p_out
            else:
                logits_h = self.halt_head(self.halt_norm(h_cur)).squeeze(-1)
                return torch.sigmoid(logits_h.float())

        accum_h = torch.zeros_like(x_flat, dtype=torch.float32)
        cum_p = torch.zeros(N, device=device, dtype=torch.float32)
        ponder_cost = torch.zeros(N, device=device, dtype=torch.float32)
        n_steps = torch.zeros(N, device=device, dtype=torch.float32)

        active_idx = torch.arange(N, device=device)
        h_active = x_flat
        x_anchor_active = x_flat

        # Step t = 0: check for 0-step immediate exit BEFORE running any expert FFN!
        p0 = compute_halt_prob(h_active, active_idx)
        halt0 = p0 >= self.act_thresh
        if halt0.any():
            h0_loc = halt0.nonzero(as_tuple=True)[0]
            h0_glob = active_idx[h0_loc]
            accum_h.index_add_(0, h0_glob, h_active.index_select(0, h0_loc).float())
            # Differentiable remainder encourages staying at 0 if profitable or lowering p0 if step 1 helps
            ponder_cost.index_copy_(0, h0_glob, 1.0 - p0[h0_loc])
        cont0 = (~halt0).nonzero(as_tuple=True)[0]
        if cont0.numel() > 0:
            c0_glob = active_idx[cont0]
            accum_h.index_add_(0, c0_glob, p0[cont0].unsqueeze(-1) * h_active.index_select(0, cont0).float())
            cum_p.index_copy_(0, c0_glob, p0[cont0])
            active_idx = c0_glob
            h_active = h_active.index_select(0, cont0)
            x_anchor_active = x_anchor_active.index_select(0, cont0)
        else:
            active_idx = active_idx[:0]

        # Steps t = 1 .. max_steps
        for t in range(1, self.max_steps + 1):
            if active_idx.numel() == 0:
                break
            h_prev = h_active
            step_idx = t - 1

            if is_intra:
                e_cur = exp_ids_all.index_select(0, active_idx)
                h_next = h_active.clone()
                for e_id in range(self.n_real):
                    loc = (e_cur == e_id).nonzero(as_tuple=True)[0]
                    if loc.numel() == 0:
                        continue
                    h_e = h_active.index_select(0, loc)
                    xa_e = x_anchor_active.index_select(0, loc)
                    h_e_new, _ = self.experts[e_id].single_step(h_e, xa_e, step_idx)
                    h_next.index_copy_(0, loc, h_e_new.to(h_next.dtype))
                h_active = h_next
            else:
                inp = h_active if step_idx == 0 else (h_active + self.beta[step_idx] * x_anchor_active)
                normed = self.step_norms[step_idx](inp)
                r_logits = self.step_routers[step_idx](normed).float()
                r_probs = F.softmax(r_logits, dim=-1, dtype=torch.float32)
                r_val, r_idx = torch.topk(r_probs, k=1, dim=-1)
                bal_losses.append(_switch_balance_loss(r_probs, r_idx, self.n_real))
                entropies.append(_router_entropy(r_probs))
                e_cur = r_idx.squeeze(-1)
                r_st = (1.0 + (r_val.squeeze(-1) - r_val.squeeze(-1).detach())).to(h_active.dtype).unsqueeze(-1)
                delta = torch.zeros_like(h_active)
                for e_id in range(self.n_real):
                    loc = (e_cur == e_id).nonzero(as_tuple=True)[0]
                    if loc.numel() == 0:
                        continue
                    d_e = self.experts[e_id](normed.index_select(0, loc))
                    delta.index_copy_(0, loc, (self.alpha[step_idx] * r_st.index_select(0, loc) * d_e).to(delta.dtype))
                h_active = h_active + delta

            n_steps.index_add_(0, active_idx, torch.ones(active_idx.size(0), device=device))

            if collect_diag:
                with torch.no_grad():
                    dn = (h_active - h_prev).float().norm(dim=-1)
                    pn = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                    rel_deltas.append((dn / pn).mean().item())
                    cos_sims.append(F.cosine_similarity(h_active.float(), h_prev.float(), dim=-1).mean().item())
                    norms.append(h_active.float().norm(dim=-1).mean().item())

            if t == self.max_steps:
                rem = 1.0 - cum_p.index_select(0, active_idx)
                accum_h.index_add_(0, active_idx, rem.unsqueeze(-1) * h_active.float())
                ponder_cost.index_copy_(0, active_idx, float(t) + rem)
                active_idx = active_idx[:0]
                break

            pt = compute_halt_prob(h_active, active_idx)
            cur_cum = cum_p.index_select(0, active_idx)
            will_halt = (cur_cum + pt) >= self.act_thresh

            if will_halt.any():
                hl = will_halt.nonzero(as_tuple=True)[0]
                hg = active_idx[hl]
                rem = 1.0 - cur_cum[hl]
                accum_h.index_add_(0, hg, rem.unsqueeze(-1) * h_active.index_select(0, hl).float())
                ponder_cost.index_copy_(0, hg, float(t) + rem)

            cont = (~will_halt).nonzero(as_tuple=True)[0]
            if cont.numel() > 0:
                cg = active_idx[cont]
                accum_h.index_add_(0, cg, pt[cont].unsqueeze(-1) * h_active.index_select(0, cont).float())
                cum_p.index_copy_(0, cg, cur_cum[cont] + pt[cont])
                active_idx = cg
                h_active = h_active.index_select(0, cont)
                x_anchor_active = x_anchor_active.index_select(0, cont)
            else:
                active_idx = active_idx[:0]
                break

        delta_final = accum_h.to(x_flat.dtype) - x_flat
        if is_intra and route_st_all is not None:
            delta_final = delta_final * route_st_all

        mean_bal = torch.stack(bal_losses).mean() if bal_losses else x_flat.new_tensor(0.0)
        mean_ent = torch.stack(entropies).mean() if entropies else x_flat.new_tensor(0.0)
        eff_lambda = self.ponder_lambda * float(self.ponder_warmup_scale)
        aux_loss = self.cfg.aux_balance_coef * mean_bal + eff_lambda * ponder_cost.mean()

        # Multiplicative dual-ascent update on ponder_lambda for auto-budget variants (after warmup)
        if self.training and self.auto_lambda and self.ponder_warmup_scale >= 1.0:
            with torch.no_grad():
                err = torch.clamp(n_steps.mean() - self.cfg.target_ffn_steps, -1.0, 1.0)
                self.ponder_lambda.mul_(torch.exp(0.025 * err)).clamp_(1e-4, 0.25)

        stats: Dict[str, torch.Tensor] = {
            "token_steps": n_steps.detach(),
            "mean_steps": n_steps.mean().detach(),
            "router_entropy": mean_ent.detach(),
            "bal_loss": mean_bal.detach(),
            "ponder_lambda": self.ponder_lambda.detach(),
        }
        if is_intra:
            # Track per-expert mean executed steps to see if symmetric experts spontaneously specialize!
            with torch.no_grad():
                per_exp = []
                for e_id in range(self.n_real):
                    m_e = (exp_ids_all == e_id)
                    per_exp.append(n_steps[m_e].mean().item() if m_e.any() else 0.0)
                stats["per_expert_steps"] = torch.tensor(per_exp)
        if collect_diag and rel_deltas:
            stats["inner_rel_delta"] = torch.tensor(rel_deltas)
            stats["inner_cos_sim"] = torch.tensor(cos_sims)
            stats["inner_norm"] = torch.tensor(norms)
        return delta_final, aux_loss, stats

    def _forward_e4_inter_v2(
        self,
        x_flat: torch.Tensor,
        collect_diag: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        E4-Inter-v2: max_steps = 8 + true 0-step skipping via 4 zero-compute slots at Step 1,
        coupled with free 1..8 cross-expert ACT halting under ONE unified Lagrangian ponder price.
        """
        N, D = x_flat.shape
        device = x_flat.device

        bal_losses: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        rel_deltas: List[float] = []
        cos_sims: List[float] = []
        norms: List[float] = []

        # Step 1 entry routing over 8 real experts + 4 zero-compute skip slots
        norm0 = self.step_norms[0](x_flat)
        r0_logits = self.step_routers[0](norm0).float()
        r0_probs = F.softmax(r0_logits, dim=-1, dtype=torch.float32)
        sel0_logits = r0_logits + self.step0_slot_bias.unsqueeze(0)
        _, r0_idx = torch.topk(sel0_logits, k=1, dim=-1)
        r0_id = r0_idx.squeeze(-1)                    # [N] in 0..11
        r0_val = r0_probs.gather(-1, r0_idx).squeeze(-1)
        bal_losses.append(_switch_balance_loss(r0_probs, r0_idx, self.n_step0_slots))
        entropies.append(_router_entropy(r0_probs))

        if self.training:
            with torch.no_grad():
                sf = F.one_hot(r0_id, num_classes=self.n_step0_slots).float().mean(dim=0)
                # Gentle dead-slot guard only (keeps zero vs real ratio free to respond to ponder_lambda)
                starved = (sf < 0.3 / self.n_step0_slots).float()
                overused = (sf > 3.0 / self.n_step0_slots).float()
                self.step0_slot_bias.add_(0.02 * (starved - overused))
                self.step0_slot_bias.sub_(self.step0_slot_bias.mean()).clamp_(-1.0, 1.0)

        # Differentiable entry cost: probability of choosing any real expert (0..7) vs 0-loop skip slots (8..11)
        p_enter_real = r0_probs[:, : self.n_real].sum(dim=-1)  # [N]

        accum_h = torch.zeros_like(x_flat, dtype=torch.float32)
        cum_p = torch.zeros(N, device=device, dtype=torch.float32)
        ponder_act = torch.zeros(N, device=device, dtype=torch.float32)
        n_steps = torch.zeros(N, device=device, dtype=torch.float32)

        is_zero = r0_id >= self.n_real
        if is_zero.any():
            z_idx = is_zero.nonzero(as_tuple=True)[0]
            accum_h.index_copy_(0, z_idx, x_flat.index_select(0, z_idx).float())

        active_idx = (~is_zero).nonzero(as_tuple=True)[0]
        if active_idx.numel() > 0:
            # Execute Step 1 ONLY for tokens routed to real experts 0..7!
            h_prev = x_flat.index_select(0, active_idx)
            x_anchor_active = h_prev
            norm0_act = norm0.index_select(0, active_idx)
            e0_act = r0_id.index_select(0, active_idx)
            r0_v_act = r0_val.index_select(0, active_idx)
            r0_st = (1.0 + (r0_v_act - r0_v_act.detach())).to(h_prev.dtype).unsqueeze(-1)

            delta1 = torch.zeros_like(h_prev)
            for e_id in range(self.n_real):
                loc = (e0_act == e_id).nonzero(as_tuple=True)[0]
                if loc.numel() == 0:
                    continue
                d_e = self.experts[e_id](norm0_act.index_select(0, loc))
                delta1.index_copy_(0, loc, (self.alpha[0] * r0_st.index_select(0, loc) * d_e).to(delta1.dtype))
            h_active = h_prev + delta1
            n_steps.index_add_(0, active_idx, torch.ones(active_idx.size(0), device=device))

            if collect_diag:
                with torch.no_grad():
                    dn = delta1.float().norm(dim=-1)
                    pn = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                    rel_deltas.append((dn / pn).mean().item())
                    cos_sims.append(F.cosine_similarity(h_active.float(), h_prev.float(), dim=-1).mean().item())
                    norms.append(h_active.float().norm(dim=-1).mean().item())

            # Check ACT halt right after Step 1 (allowing exit at exact step 1!)
            p1 = torch.sigmoid(self.halt_head(self.halt_norm(h_active)).squeeze(-1).float())
            halt1 = p1 >= self.act_thresh
            if halt1.any():
                hl = halt1.nonzero(as_tuple=True)[0]
                hg = active_idx[hl]
                accum_h.index_add_(0, hg, h_active.index_select(0, hl).float())
                ponder_act.index_copy_(0, hg, 1.0 - p1[hl])
            cont1 = (~halt1).nonzero(as_tuple=True)[0]
            if cont1.numel() > 0:
                cg = active_idx[cont1]
                accum_h.index_add_(0, cg, p1[cont1].unsqueeze(-1) * h_active.index_select(0, cont1).float())
                cum_p.index_copy_(0, cg, p1[cont1])
                active_idx = cg
                h_active = h_active.index_select(0, cont1)
                x_anchor_active = x_anchor_active.index_select(0, cont1)
            else:
                active_idx = active_idx[:0]

            # Steps t = 2 .. max_steps (8)
            for t in range(2, self.max_steps + 1):
                if active_idx.numel() == 0:
                    break
                h_prev = h_active
                step_idx = t - 1
                inp = h_active + self.beta[step_idx] * x_anchor_active
                normed = self.step_norms[step_idx](inp)
                r_logits = self.step_routers[step_idx](normed).float()
                r_probs = F.softmax(r_logits, dim=-1, dtype=torch.float32)
                r_val, r_idx = torch.topk(r_probs, k=1, dim=-1)
                bal_losses.append(_switch_balance_loss(r_probs, r_idx, self.n_real))
                entropies.append(_router_entropy(r_probs))
                e_cur = r_idx.squeeze(-1)
                r_st = (1.0 + (r_val.squeeze(-1) - r_val.squeeze(-1).detach())).to(h_active.dtype).unsqueeze(-1)

                delta = torch.zeros_like(h_active)
                for e_id in range(self.n_real):
                    loc = (e_cur == e_id).nonzero(as_tuple=True)[0]
                    if loc.numel() == 0:
                        continue
                    d_e = self.experts[e_id](normed.index_select(0, loc))
                    delta.index_copy_(0, loc, (self.alpha[step_idx] * r_st.index_select(0, loc) * d_e).to(delta.dtype))
                h_active = h_active + delta
                n_steps.index_add_(0, active_idx, torch.ones(active_idx.size(0), device=device))

                if collect_diag:
                    with torch.no_grad():
                        dn = delta.float().norm(dim=-1)
                        pn = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                        rel_deltas.append((dn / pn).mean().item())
                        cos_sims.append(F.cosine_similarity(h_active.float(), h_prev.float(), dim=-1).mean().item())
                        norms.append(h_active.float().norm(dim=-1).mean().item())

                if t == self.max_steps:
                    rem = 1.0 - cum_p.index_select(0, active_idx)
                    accum_h.index_add_(0, active_idx, rem.unsqueeze(-1) * h_active.float())
                    ponder_act.index_copy_(0, active_idx, float(t - 1) + rem)
                    active_idx = active_idx[:0]
                    break

                pt = torch.sigmoid(self.halt_head(self.halt_norm(h_active)).squeeze(-1).float())
                cur_cum = cum_p.index_select(0, active_idx)
                will_halt = (cur_cum + pt) >= self.act_thresh

                if will_halt.any():
                    hl = will_halt.nonzero(as_tuple=True)[0]
                    hg = active_idx[hl]
                    rem = 1.0 - cur_cum[hl]
                    accum_h.index_add_(0, hg, rem.unsqueeze(-1) * h_active.index_select(0, hl).float())
                    ponder_act.index_copy_(0, hg, float(t - 1) + rem)

                cont = (~will_halt).nonzero(as_tuple=True)[0]
                if cont.numel() > 0:
                    cg = active_idx[cont]
                    accum_h.index_add_(0, cg, pt[cont].unsqueeze(-1) * h_active.index_select(0, cont).float())
                    cum_p.index_copy_(0, cg, cur_cum[cont] + pt[cont])
                    active_idx = cg
                    h_active = h_active.index_select(0, cont)
                    x_anchor_active = x_anchor_active.index_select(0, cont)
                else:
                    active_idx = active_idx[:0]
                    break

        delta_final = accum_h.to(x_flat.dtype) - x_flat
        mean_bal = torch.stack(bal_losses).mean() if bal_losses else x_flat.new_tensor(0.0)
        mean_ent = torch.stack(entropies).mean() if entropies else x_flat.new_tensor(0.0)
        eff_lambda = self.ponder_lambda * float(self.ponder_warmup_scale)
        # Unified ponder cost: p_enter_real (cost of entering step 1 vs 0-skip) + ponder_act (cost of extra steps 2..8)
        total_ponder = (p_enter_real + ponder_act).mean()
        aux_loss = self.cfg.aux_balance_coef * mean_bal + eff_lambda * total_ponder

        if self.training and self.auto_lambda and self.ponder_warmup_scale >= 1.0:
            with torch.no_grad():
                err = torch.clamp(n_steps.mean() - self.cfg.target_ffn_steps, -1.0, 1.0)
                self.ponder_lambda.mul_(torch.exp(0.025 * err)).clamp_(1e-4, 0.25)

        stats: Dict[str, torch.Tensor] = {
            "token_steps": n_steps.detach(),
            "mean_steps": n_steps.mean().detach(),
            "router_entropy": mean_ent.detach(),
            "bal_loss": mean_bal.detach(),
            "ponder_lambda": self.ponder_lambda.detach(),
        }
        if collect_diag and rel_deltas:
            stats["inner_rel_delta"] = torch.tensor(rel_deltas)
            stats["inner_cos_sim"] = torch.tensor(cos_sims)
            stats["inner_norm"] = torch.tensor(norms)
        return delta_final, aux_loss, stats

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)
        if self.arch in ("c0_vanilla_moe", "c2_moe_pp", "e2_hetero_intra"):
            delta, aux, stats = self._forward_slot_routed(x_flat, self.slot_depths, collect_diag)
        elif self.arch == "e2_hetero_rand":
            delta, aux, stats = self._forward_e2_rand(x_flat, collect_diag)
        elif self.arch == "e3a_learnable_depth":
            delta, aux, stats = self._forward_e3a(x_flat, collect_diag)
        elif self.arch in ("e3b_dynamic_intra", "e3b_dynamic_inter"):
            delta, aux, stats = self._forward_e3b(x_flat, collect_diag)
        elif self.arch in ("e4_act_intra_auto", "e4_act_intra_free", "e4_act_inter_auto"):
            delta, aux, stats = self._forward_e4_act(x_flat, collect_diag)
        elif self.arch == "e4_act_inter_v2":
            delta, aux, stats = self._forward_e4_inter_v2(x_flat, collect_diag)
        else:
            raise ValueError(self.arch)
        stats["token_steps"] = stats["token_steps"].view(B, T)
        return delta.view(B, T, D), aux, stats


class DenseBlock(nn.Module):
    """Standard Transformer block used identically for Prelude (Layer 0) and Coda (Last Layer)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUExpert(cfg.d_model, cfg.d_ff_dense)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MoEBlock(nn.Module):
    """Core Transformer block with CausalSelfAttention + SpectrumMoELayer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
        self.moe = SpectrumMoELayer(cfg)

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x = x + self.attn(self.norm1(x))
        # Note: SpectrumMoELayer applies its own per-step RMSNorm inside each expert
        delta, aux, stats = self.moe(x, collect_diag=collect_diag)
        return x + delta, aux, stats


class WholeBlockLoopedCore(nn.Module):
    """
    Control 1 (Q1): Whole-Block Fixed Loop-MoE (LoopMoE + LOOM recipe).
    For 4 effective core passes: 2 physical layers looped 2 times (total 4 passes),
    each physical layer has 2 * n_real_experts = 16 experts => exact same 32 core experts
    and exact same 4 Attn + 8 Expert FFN compute as C0 / E2!
    Includes per-loop routers, per-loop norms (Iter-Norm), residual scaling, and input anchor.
    """

    def __init__(self, cfg: ModelConfig, n_core_effective: int = 4, n_loops: int = 2):
        super().__init__()
        assert n_core_effective % n_loops == 0
        self.n_loops = n_loops
        self.n_phys = n_core_effective // n_loops
        self.n_experts = cfg.n_real_experts * n_loops  # 16 experts per physical layer => 32 total!
        self.top_k = cfg.top_k
        self.aux_balance_coef = cfg.aux_balance_coef

        self.attns = nn.ModuleList([
            CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
            for _ in range(self.n_phys)
        ])
        self.experts = nn.ModuleList([
            nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_experts)])
            for _ in range(self.n_phys)
        ])
        # Per-(loop, phys) independent norms, routers, residual scales & input anchor (LOOM/LoopMoE recipe)
        self.attn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.routers = nn.ModuleList([
            nn.Linear(cfg.d_model, self.n_experts, bias=False) for _ in range(n_core_effective)
        ])
        self.attn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.ffn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.input_beta = nn.Parameter(torch.full((n_core_effective,), cfg.input_anchor_init))

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        x_anchor = x
        h = x
        total_aux = x.new_tensor(0.0, dtype=torch.float32)
        all_stats: List[Dict[str, torch.Tensor]] = []

        pass_idx = 0
        for loop_idx in range(self.n_loops):
            for p_idx in range(self.n_phys):
                inp_a = h if pass_idx == 0 else (h + self.input_beta[pass_idx] * x_anchor)
                h = h + self.attn_alpha[pass_idx] * self.attns[p_idx](self.attn_norms[pass_idx](inp_a))

                h_flat = h.reshape(B * T, D)
                normed = self.ffn_norms[pass_idx](h_flat)
                logits = self.routers[pass_idx](normed)
                probs = F.softmax(logits, dim=-1, dtype=torch.float32)
                topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
                topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(h.dtype)
                bal_loss = _switch_balance_loss(probs, topk_idx, self.n_experts)
                total_aux = total_aux + self.aux_balance_coef * bal_loss

                delta = torch.zeros_like(h_flat)
                for e_id in range(self.n_experts):
                    mask = (topk_idx == e_id)
                    tok_idx, k_pos = mask.nonzero(as_tuple=True)
                    if tok_idx.numel() == 0:
                        continue
                    d_e = self.experts[p_idx][e_id](normed.index_select(0, tok_idx))
                    w_e = topk_w[tok_idx, k_pos].unsqueeze(-1)
                    delta.index_add_(0, tok_idx, (d_e * w_e).to(delta.dtype))

                h = h + self.ffn_alpha[pass_idx] * delta.view(B, T, D)
                token_steps = torch.full((B, T), float(self.top_k), device=x.device)
                all_stats.append({
                    "token_steps": token_steps,
                    "mean_steps": token_steps.mean(),
                    "router_entropy": _router_entropy(probs).detach(),
                    "bal_loss": bal_loss.detach(),
                })
                pass_idx += 1

        return h, total_aux, all_stats


class WholeBlockHeteroLoopedCore(nn.Module):
    """
    C1 + E2 Combo: Whole-Block Loop (Attention + MoE looped 2x) COMBINED with
    Heterogeneous-Depth Expert Pool ([8x1, 4x2, 4x4] real experts + 16 zero slots per physical layer, Top-2).
    - Exact same 32 core real experts (~40.5M params) as C1.
    - Cross-pass shared `cost_bias` locks the 4-pass global mean FFN depth to exact 2.00x,
      allowing Loop 1 and Loop 2 to asymmetrically differentiate (e.g., coarse sketch vs deep refine)!
    """

    def __init__(self, cfg: ModelConfig, n_core_effective: int = 4, n_loops: int = 2):
        super().__init__()
        assert n_core_effective % n_loops == 0
        self.cfg = cfg
        self.n_loops = n_loops
        self.n_phys = n_core_effective // n_loops
        self.n_real = cfg.n_real_experts * n_loops  # 16 real experts per physical layer => 32 total
        self.n_zero = cfg.hetero_zero_slots * n_loops  # 16 zero slots
        self.n_slots = self.n_real + self.n_zero       # 32 routing slots
        self.top_k = cfg.top_k
        self.aux_balance_coef = cfg.aux_balance_coef

        # Pyramid depths per physical layer: 8x1 + 4x2 + 4x4 + 16x0 => sum=32 => mean=1.0/pick => 2.0/token for Top-2!
        self.real_depths = [1] * (self.n_real // 2) + [2] * (self.n_real // 4) + [4] * (self.n_real - self.n_real // 2 - self.n_real // 4)
        self.slot_depths = self.real_depths + [0] * self.n_zero

        self.attns = nn.ModuleList([
            CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
            for _ in range(self.n_phys)
        ])
        self.experts = nn.ModuleList([
            nn.ModuleList([
                RecurrentExpertWrapper(
                    cfg.d_model, cfg.d_ff, max(1, d),
                    cfg.input_anchor_init, cfg.step_lora_rank,
                )
                for d in self.real_depths
            ])
            for _ in range(self.n_phys)
        ])

        self.attn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.routers = nn.ModuleList([
            nn.Linear(cfg.d_model, self.n_slots, bias=False) for _ in range(n_core_effective)
        ])
        self.attn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.ffn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.input_beta = nn.Parameter(torch.full((n_core_effective,), cfg.input_anchor_init))

        # Per-pass gentle dead-expert guard + ONE cross-pass shared cost_bias locking global average to 2.00x
        self.register_buffer("slot_biases", torch.zeros(n_core_effective, self.n_slots))
        self.register_buffer("cost_bias", torch.tensor(0.0))

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        x_anchor = x
        h = x
        total_aux = x.new_tensor(0.0, dtype=torch.float32)
        all_stats: List[Dict[str, torch.Tensor]] = []
        depths_t = torch.tensor(self.slot_depths, device=x.device, dtype=torch.float32)

        pass_idx = 0
        pass_mean_steps: List[torch.Tensor] = []
        for loop_idx in range(self.n_loops):
            for p_idx in range(self.n_phys):
                inp_a = h if pass_idx == 0 else (h + self.input_beta[pass_idx] * x_anchor)
                h = h + self.attn_alpha[pass_idx] * self.attns[p_idx](self.attn_norms[pass_idx](inp_a))

                h_flat = h.reshape(B * T, D)
                logits = self.routers[pass_idx](h_flat).float()
                probs = F.softmax(logits, dim=-1, dtype=torch.float32)
                sel_logits = (
                    logits
                    + self.slot_biases[pass_idx].unsqueeze(0)
                    - self.cost_bias * (depths_t.unsqueeze(0) - 1.0)
                )
                _, topk_idx = torch.topk(sel_logits, k=self.top_k, dim=-1)
                topk_vals = probs.gather(-1, topk_idx)
                topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(h.dtype)

                bal_loss = _switch_balance_loss(probs, topk_idx, self.n_slots)
                total_aux = total_aux + self.aux_balance_coef * bal_loss

                token_steps = depths_t[topk_idx].sum(dim=-1)  # [N]
                pass_mean_steps.append(token_steps.mean())

                if self.training:
                    with torch.no_grad():
                        slot_frac = F.one_hot(topk_idx, num_classes=self.n_slots).float().mean(dim=(0, 1))
                        # Gentle per-pass dead-expert protection (does NOT force equal steps across loops)
                        self.slot_biases[pass_idx].add_(0.03 * (1.0 / self.n_slots - slot_frac))
                        self.slot_biases[pass_idx].sub_(self.slot_biases[pass_idx].mean()).clamp_(-1.5, 1.5)

                delta = torch.zeros_like(h_flat)
                inner_diags: List[Dict[str, List[float]]] = []
                for e_id in range(self.n_real):
                    d = self.real_depths[e_id]
                    mask = (topk_idx == e_id)
                    tok_idx, k_pos = mask.nonzero(as_tuple=True)
                    if tok_idx.numel() == 0:
                        continue
                    x_e = h_flat.index_select(0, tok_idx)
                    w_e = topk_w[tok_idx, k_pos].unsqueeze(-1)
                    delta_e, diag_e = self.experts[p_idx][e_id].forward_n_steps(
                        x_e, d, collect_diag=(collect_diag and d > 1)
                    )
                    if diag_e is not None:
                        inner_diags.append(diag_e)
                    delta.index_add_(0, tok_idx, (delta_e * w_e).to(delta.dtype))

                h = h + self.ffn_alpha[pass_idx] * delta.view(B, T, D)
                st: Dict[str, torch.Tensor] = {
                    "token_steps": token_steps.detach().view(B, T),
                    "mean_steps": token_steps.mean().detach(),
                    "router_entropy": _router_entropy(probs).detach(),
                    "bal_loss": bal_loss.detach(),
                }
                if collect_diag and inner_diags:
                    max_s = max(len(dg["rel_delta"]) for dg in inner_diags)
                    st["inner_rel_delta"] = torch.tensor([
                        sum(dg["rel_delta"][s] for dg in inner_diags if s < len(dg["rel_delta"]))
                        / sum(1 for dg in inner_diags if s < len(dg["rel_delta"]))
                        for s in range(max_s)
                    ])
                    st["inner_cos_sim"] = torch.tensor([
                        sum(dg["cos_sim"][s] for dg in inner_diags if s < len(dg["cos_sim"]))
                        / sum(1 for dg in inner_diags if s < len(dg["cos_sim"]))
                        for s in range(max_s)
                    ])
                    st["inner_norm"] = torch.tensor([
                        sum(dg["norm"][s] for dg in inner_diags if s < len(dg["norm"]))
                        / sum(1 for dg in inner_diags if s < len(dg["norm"]))
                        for s in range(max_s)
                    ])
                all_stats.append(st)
                pass_idx += 1

        # Update cross-pass shared cost_bias once based on global 4-pass mean FFN steps
        if self.training:
            with torch.no_grad():
                global_mean = torch.stack(pass_mean_steps).mean()
                step_err = global_mean - self.cfg.target_ffn_steps
                self.cost_bias.add_(0.02 * torch.clamp(step_err, -1.0, 1.0)).clamp_(-2.0, 2.0)

        return h, total_aux, all_stats


def _sigmoid_dyn_width_moe(
    normed: torch.Tensor,
    router: nn.Linear,
    experts: nn.ModuleList,
    slot_bias: torch.Tensor,
    width_thresh: torch.Tensor,
    max_k: int,
    training: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Direction 2 / 3 helper: Sigmoid Dynamic-Width MoE (0..max_k concurrent experts per token).
    - Tokens with 0 experts above threshold perform ZERO expert matmuls (full MoE++ skipping!).
    - Hard tokens activate up to `max_k` (6) distinct experts in parallel (zero serial tail latency!).
    - Unnormalized sigmoid weighting ensures non-zero gradients even when active_k == 1.
    Returns (delta, bal_loss, active_counts [N], router_entropy).
    """
    N, D = normed.shape
    n_exp = len(experts)
    logits = router(normed).float()
    s = torch.sigmoid(logits)                                  # [N, E]
    sel = s + slot_bias.unsqueeze(0)
    top_vals, top_idx = torch.topk(sel, k=min(max_k, n_exp), dim=-1)  # [N, K]
    active_mask = top_vals > width_thresh                      # [N, K]
    raw_s = s.gather(-1, top_idx)                              # [N, K]
    active_counts = active_mask.float().sum(dim=-1)            # [N] in 0..max_k

    # Smooth load-balancing loss on normalized sigmoid probabilities
    p_soft = s / s.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    one_hot = F.one_hot(top_idx, num_classes=n_exp).float() * active_mask.unsqueeze(-1).float()
    total_act = active_mask.float().sum().clamp_min(1.0)
    f = one_hot.sum(dim=(0, 1)) / total_act
    P = p_soft.mean(dim=0)
    bal_loss = n_exp * torch.sum(f * P)
    ent = _router_entropy(p_soft)

    if training:
        with torch.no_grad():
            slot_bias.add_(0.02 * (1.0 / n_exp - f))
            slot_bias.sub_(slot_bias.mean()).clamp_(-0.4, 0.4)

    delta = torch.zeros_like(normed)
    # Scale by 0.5 so mean_k=2 with s~0.65 yields ~0.65 magnitude (matches Top-2 softmax scale cleanly)
    for e_id in range(n_exp):
        mask = (top_idx == e_id) & active_mask
        tok_idx, k_pos = mask.nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        d_e = experts[e_id](normed.index_select(0, tok_idx))
        w_e = (0.5 * raw_s[tok_idx, k_pos]).to(d_e.dtype).unsqueeze(-1)
        delta.index_add_(0, tok_idx, (d_e * w_e).to(delta.dtype))

    return delta, bal_loss, active_counts, ent


class WholeBlockDynWidthCore(nn.Module):
    """
    Direction 2 (`c1_dyn_width`): C1 Whole-Block Loop (2 phys layers x 2 loops = 4 passes, 16 experts/phys)
    with Zero-Overhead Sigmoid Dynamic-Width Reallocation (K in 0..6 concurrent experts/token).
    - Exact same 32 core experts (~40.53M params) as C1.
    - Cross-pass shared `width_thresh` locks global mean active experts to exact 2.00x (12.97 PF).
    """

    def __init__(self, cfg: ModelConfig, n_core_effective: int = 4, n_loops: int = 2, max_k: int = 6):
        super().__init__()
        assert n_core_effective % n_loops == 0
        self.cfg = cfg
        self.n_loops = n_loops
        self.n_phys = n_core_effective // n_loops
        self.n_experts = cfg.n_real_experts * n_loops  # 16 per physical layer => 32 total
        self.max_k = max_k
        self.aux_balance_coef = cfg.aux_balance_coef

        self.attns = nn.ModuleList([
            CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
            for _ in range(self.n_phys)
        ])
        self.experts = nn.ModuleList([
            nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_experts)])
            for _ in range(self.n_phys)
        ])
        self.attn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.routers = nn.ModuleList([
            nn.Linear(cfg.d_model, self.n_experts, bias=False) for _ in range(n_core_effective)
        ])
        self.attn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.ffn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.input_beta = nn.Parameter(torch.full((n_core_effective,), cfg.input_anchor_init))

        self.register_buffer("slot_biases", torch.zeros(n_core_effective, self.n_experts))
        # Init threshold ~0.60 so at random router init ~2/16 experts exceed threshold right away
        self.register_buffer("width_thresh", torch.tensor(0.60))

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        x_anchor = x
        h = x
        total_aux = x.new_tensor(0.0, dtype=torch.float32)
        all_stats: List[Dict[str, torch.Tensor]] = []
        pass_means: List[torch.Tensor] = []

        pass_idx = 0
        for loop_idx in range(self.n_loops):
            for p_idx in range(self.n_phys):
                inp_a = h if pass_idx == 0 else (h + self.input_beta[pass_idx] * x_anchor)
                h = h + self.attn_alpha[pass_idx] * self.attns[p_idx](self.attn_norms[pass_idx](inp_a))

                h_flat = h.reshape(B * T, D)
                normed = self.ffn_norms[pass_idx](h_flat)
                delta, bal_loss, act_counts, ent = _sigmoid_dyn_width_moe(
                    normed,
                    self.routers[pass_idx],
                    self.experts[p_idx],
                    self.slot_biases[pass_idx],
                    self.width_thresh,
                    self.max_k,
                    self.training,
                )
                total_aux = total_aux + self.aux_balance_coef * bal_loss
                h = h + self.ffn_alpha[pass_idx] * delta.view(B, T, D)
                pass_means.append(act_counts.mean())
                all_stats.append({
                    "token_steps": act_counts.detach().view(B, T),
                    "mean_steps": act_counts.mean().detach(),
                    "router_entropy": ent.detach(),
                    "bal_loss": bal_loss.detach(),
                })
                pass_idx += 1

        if self.training:
            with torch.no_grad():
                global_k = torch.stack(pass_means).mean()
                err = torch.clamp(global_k - self.cfg.target_ffn_steps, -1.0, 1.0)
                self.width_thresh.add_(0.015 * err).clamp_(0.05, 0.95)

        return h, total_aux, all_stats


class WholeBlockEarlyExitCore(nn.Module):
    """
    Direction 1 (`c1_block_early_exit`, use_dyn_width=False) & Direction 3 (`c1_2d_width_depth`, use_dyn_width=True):
    Whole-Block Dynamic Early-Exit Looped MoE with Hybrid KV Cache Reuse!
    - 2 physical layers x 16 experts (= 32 core experts, ~40.6M params, identical to C1).
    - Loop distribution per sequence (exact Mixture-of-Depths rectangular compaction):
        50% easy tokens exit after Loop 1 (skipping Loop 2..4 Attn + MoE completely!)
        25% medium tokens exit after Loop 2
        25% hardest tokens run Loop 3 -> Loop 4 (8 effective core layers!)
      Exact average loops = 0.50*1 + 0.25*2 + 0.25*4 = 2.00 loops (= 4.00 Attn passes = 12.97 PF!).
    - Loop 2/3/4 use Hybrid KV Causal Attention: fresh Q/K/V on active tokens only + read-only Loop-1 KV
      for exited tokens (zero KV-cache hole, 100% full context visibility, real compute skipping!).
    - When `use_dyn_width=True` (Direction 3): also unlocks 0..6 Sigmoid Dynamic Width per pass
      with a single global `width_thresh` locking total FFN calls = 8.0/token (exact 12.97 PF!).
    """

    def __init__(self, cfg: ModelConfig, use_dyn_width: bool = False, max_k: int = 6):
        super().__init__()
        self.cfg = cfg
        self.use_dyn_width = use_dyn_width
        self.max_loops = 4
        self.n_phys = 2
        self.n_passes = self.max_loops * self.n_phys  # 8 passes total
        self.n_experts = cfg.n_real_experts * 2       # 16 per phys layer => 32 total
        self.top_k = cfg.top_k
        self.max_k = max_k
        self.aux_balance_coef = cfg.aux_balance_coef

        self.attns = nn.ModuleList([
            CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
            for _ in range(self.n_phys)
        ])
        self.experts = nn.ModuleList([
            nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_experts)])
            for _ in range(self.n_phys)
        ])
        self.attn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.n_passes)])
        self.ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.n_passes)])
        self.routers = nn.ModuleList([
            nn.Linear(cfg.d_model, self.n_experts, bias=False) for _ in range(self.n_passes)
        ])
        self.attn_alpha = nn.Parameter(torch.full((self.n_passes,), 1.0 / math.sqrt(2.0)))
        self.ffn_alpha = nn.Parameter(torch.full((self.n_passes,), 1.0 / math.sqrt(2.0)))
        self.input_beta = nn.Parameter(torch.full((self.n_passes,), cfg.input_anchor_init))

        # Two whole-block exit gates: after Loop 1 (keep top 50%) and after Loop 2 (keep top 25% of original)
        self.exit_norm_1 = RMSNorm(cfg.d_model)
        self.exit_gate_1 = nn.Linear(cfg.d_model, 1, bias=True)
        self.exit_norm_2 = RMSNorm(cfg.d_model)
        self.exit_gate_2 = nn.Linear(cfg.d_model, 1, bias=True)

        if use_dyn_width:
            self.register_buffer("slot_biases", torch.zeros(self.n_passes, self.n_experts))
            self.register_buffer("width_thresh", torch.tensor(0.60))

    def _run_moe(
        self,
        h_in: torch.Tensor,
        pass_idx: int,
        p_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run MoE on tensor [B, M, D] -> returns (delta [B, M, D], bal_loss, active_k [B, M], ent)."""
        B, M, D = h_in.shape
        normed = self.ffn_norms[pass_idx](h_in.reshape(B * M, D))
        if self.use_dyn_width:
            delta, bal_loss, act_k, ent = _sigmoid_dyn_width_moe(
                normed,
                self.routers[pass_idx],
                self.experts[p_idx],
                self.slot_biases[pass_idx],
                self.width_thresh,
                self.max_k,
                self.training,
            )
            return delta.view(B, M, D), bal_loss, act_k.view(B, M), ent

        logits = self.routers[pass_idx](normed).float()
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(h_in.dtype)
        bal_loss = _switch_balance_loss(probs, topk_idx, self.n_experts)
        ent = _router_entropy(probs)

        delta = torch.zeros_like(normed)
        for e_id in range(self.n_experts):
            mask = (topk_idx == e_id)
            tok_idx, k_pos = mask.nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            d_e = self.experts[p_idx][e_id](normed.index_select(0, tok_idx))
            w_e = topk_w[tok_idx, k_pos].unsqueeze(-1)
            delta.index_add_(0, tok_idx, (d_e * w_e).to(delta.dtype))
        act_k = torch.full((B, M), float(self.top_k), device=h_in.device)
        return delta.view(B, M, D), bal_loss, act_k, ent

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        device = x.device
        x_anchor = x
        h = x

        bal_list: List[torch.Tensor] = []
        ent_list: List[torch.Tensor] = []
        per_pass_total_k: List[torch.Tensor] = []  # [B, T] per logical pass slot
        # Track total executed FFN expert calls per token [B, T] and per-loop width/depth stats
        total_ffn_calls = torch.zeros((B, T), device=device, dtype=torch.float32)
        token_loops = torch.ones((B, T), device=device, dtype=torch.float32)

        # ---- Loop 1 (Pass 0, 1): ALL 100% tokens run, populating base KV caches ----
        k_caches: List[torch.Tensor] = []
        v_caches: List[torch.Tensor] = []
        loop1_k_sum = torch.zeros((B, T), device=device, dtype=torch.float32)
        for p_idx in range(self.n_phys):
            pass_idx = p_idx
            inp_a = h if pass_idx == 0 else (h + self.input_beta[pass_idx] * x_anchor)
            attn_out, kc, vc = self.attns[p_idx].forward_with_kv(self.attn_norms[pass_idx](inp_a))
            k_caches.append(kc)
            v_caches.append(vc)
            h = h + self.attn_alpha[pass_idx] * attn_out

            delta, bal, act_k, ent = self._run_moe(h, pass_idx, p_idx)
            h = h + self.ffn_alpha[pass_idx] * delta
            bal_list.append(bal)
            ent_list.append(ent)
            total_ffn_calls = total_ffn_calls + act_k
            loop1_k_sum = loop1_k_sum + act_k
            per_pass_total_k.append(act_k.detach())

        # ---- Exit Gate 1: select Top-50% hardest tokens per sequence to enter Loop 2 ----
        M1 = max(1, int(round(T * 0.50)))
        s1 = self.exit_gate_1(self.exit_norm_1(h)).squeeze(-1)  # [B, T]
        _, top1_idx = torch.topk(s1, k=M1, dim=1, sorted=False)
        pos1, _ = torch.sort(top1_idx, dim=1)                    # [B, M1] ascending positions
        s1_sel = torch.sigmoid(s1.gather(1, pos1).float())
        st1 = (1.0 + (s1_sel - s1_sel.detach())).to(h.dtype).unsqueeze(-1)  # [B, M1, 1]

        pos1_exp = pos1.unsqueeze(-1).expand(B, M1, D)
        h_act1 = h.gather(1, pos1_exp)
        x0_act1 = x_anchor.gather(1, pos1_exp)
        h_before_L2 = h_act1

        # ---- Loop 2 (Pass 2, 3): ONLY 50% active tokens run with Hybrid KV Attention ----
        loop2_k_full = torch.zeros((B, T), device=device, dtype=torch.float32)
        for p_idx in range(self.n_phys):
            pass_idx = 2 + p_idx
            inp_a = h_act1 + self.input_beta[pass_idx] * x0_act1
            attn_out, k_caches[p_idx], v_caches[p_idx] = self.attns[p_idx].forward_sparse_hybrid_kv(
                self.attn_norms[pass_idx](inp_a), pos1, k_caches[p_idx], v_caches[p_idx]
            )
            h_act1 = h_act1 + self.attn_alpha[pass_idx] * attn_out

            delta, bal, act_k, ent = self._run_moe(h_act1, pass_idx, p_idx)
            h_act1 = h_act1 + self.ffn_alpha[pass_idx] * delta
            bal_list.append(bal)
            ent_list.append(ent)
            total_ffn_calls = total_ffn_calls.scatter_add(1, pos1, act_k)
            loop2_k_full = loop2_k_full.scatter_add(1, pos1, act_k.detach())

        # Straight-Through Loop 2 residual commit
        h_act1 = h_before_L2 + st1 * (h_act1 - h_before_L2)
        h = h.scatter(1, pos1_exp, h_act1)
        token_loops = token_loops.scatter_add(1, pos1, torch.ones((B, M1), device=device))

        # ---- Exit Gate 2: select Top-25% of original tokens (half of M1) for Loops 3 & 4 ----
        M2 = max(1, min(M1, int(round(T * 0.25))))
        s2 = self.exit_gate_2(self.exit_norm_2(h_act1)).squeeze(-1)  # [B, M1]
        _, local2_idx = torch.topk(s2, k=M2, dim=1, sorted=False)
        local2_idx, _ = torch.sort(local2_idx, dim=1)                # ascending inside pos1 => ascending pos2!
        pos2 = pos1.gather(1, local2_idx)                            # [B, M2] original positions
        s2_sel = torch.sigmoid(s2.gather(1, local2_idx).float())
        st2 = (1.0 + (s2_sel - s2_sel.detach())).to(h.dtype).unsqueeze(-1)

        local2_exp = local2_idx.unsqueeze(-1).expand(B, M2, D)
        h_act2 = h_act1.gather(1, local2_exp)
        x0_act2 = x0_act1.gather(1, local2_exp)
        h_before_L34 = h_act2

        # ---- Loops 3 & 4 (Pass 4, 5, 6, 7): ONLY 25% hardest tokens run (8 effective layers!) ----
        loop34_k_full = torch.zeros((B, T), device=device, dtype=torch.float32)
        for loop_idx in (2, 3):
            for p_idx in range(self.n_phys):
                pass_idx = loop_idx * self.n_phys + p_idx
                inp_a = h_act2 + self.input_beta[pass_idx] * x0_act2
                attn_out, k_caches[p_idx], v_caches[p_idx] = self.attns[p_idx].forward_sparse_hybrid_kv(
                    self.attn_norms[pass_idx](inp_a), pos2, k_caches[p_idx], v_caches[p_idx]
                )
                h_act2 = h_act2 + self.attn_alpha[pass_idx] * attn_out

                delta, bal, act_k, ent = self._run_moe(h_act2, pass_idx, p_idx)
                h_act2 = h_act2 + self.ffn_alpha[pass_idx] * delta
                bal_list.append(bal)
                ent_list.append(ent)
                total_ffn_calls = total_ffn_calls.scatter_add(1, pos2, act_k)
                loop34_k_full = loop34_k_full.scatter_add(1, pos2, act_k.detach())

        # Straight-Through Loop 3-4 residual commit
        h_act2 = h_before_L34 + st2 * (h_act2 - h_before_L34)
        pos2_exp = pos2.unsqueeze(-1).expand(B, M2, D)
        h = h.scatter(1, pos2_exp, h_act2)
        token_loops = token_loops.scatter_add(1, pos2, torch.full((B, M2), 2.0, device=device))

        # Update cross-loop global width threshold for Direction 3 (locks total_ffn_calls / 4 == 2.00x!)
        equiv_steps_per_core_layer = total_ffn_calls / 4.0  # [B, T], mean == 2.00x at matched FLOPs!
        if self.training and self.use_dyn_width:
            with torch.no_grad():
                err = torch.clamp(equiv_steps_per_core_layer.mean() - self.cfg.target_ffn_steps, -1.0, 1.0)
                self.width_thresh.add_(0.015 * err).clamp_(0.05, 0.95)

        mean_bal = torch.stack(bal_list).mean()
        mean_ent = torch.stack(ent_list).mean()
        total_aux = 4.0 * self.aux_balance_coef * mean_bal  # matches 4-layer normalization in SpectrumLoopLM

        # Package 4 logical-slot stats so SpectrumLoopLM & eval_diagnostics compute exact mean_steps & heatmaps!
        # Slot 0: Loop-1 pass0, Slot 1: Loop-1 pass1, Slot 2: Loop-2 total, Slot 3: Loop-3+4 total
        logical_slots = [per_pass_total_k[0], per_pass_total_k[1], loop2_k_full, loop34_k_full]
        all_stats: List[Dict[str, torch.Tensor]] = []
        for s_k in logical_slots:
            all_stats.append({
                "token_steps": s_k.detach(),
                "mean_steps": s_k.mean().detach(),
                "router_entropy": mean_ent.detach(),
                "bal_loss": mean_bal.detach(),
            })
        # Also attach 2D width-vs-depth correlation diagnostic for Direction 3
        if collect_diag:
            all_stats[0]["token_loops_2d"] = token_loops.detach()
            all_stats[0]["loop1_width_2d"] = (loop1_k_sum / 2.0).detach()

        return h, total_aux, all_stats


class WholeBlockLoopSkipCore(nn.Module):
    """
    Direction 1B (`c1c2_loop_skip`): Fusion of the ONLY two Pareto-frontier winners!
    - C1 Whole-Block Loop backbone: 2 physical layers looped 2x = 4 passes, 16 real experts/phys (= 32 total core experts,
      exact ~40.5M params), per-pass Iter-Norm, per-pass LOOM router, learned attn/ffn alpha, input anchor beta.
    - C2 MoE++ {0, 1} Zero-Compute Skip: each pass's router chooses Top-2 out of (16 real experts + 16 zero slots = 32 slots).
      Zero-slots do ZERO matmuls (~1.0 FFN step/pass => ~18% FLOPs saved per token), reinvesting saved FLOPs into
      ~21% MORE unique training tokens to match exact 12.97 PF Equal-Compute against C1 & C0!
    """

    def __init__(self, cfg: ModelConfig, n_core_effective: int = 4, n_loops: int = 2):
        super().__init__()
        assert n_core_effective % n_loops == 0
        self.n_loops = n_loops
        self.n_phys = n_core_effective // n_loops
        self.n_real = cfg.n_real_experts * n_loops      # 16 real experts/phys => 32 total
        self.n_zero = cfg.hetero_zero_slots * n_loops   # 16 zero slots/phys => 50/50 skip ratio like C2
        self.n_slots = self.n_real + self.n_zero        # 32 routing slots
        self.top_k = cfg.top_k
        self.aux_balance_coef = cfg.aux_balance_coef

        self.attns = nn.ModuleList([
            CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
            for _ in range(self.n_phys)
        ])
        self.experts = nn.ModuleList([
            nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_real)])
            for _ in range(self.n_phys)
        ])
        self.attn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.routers = nn.ModuleList([
            nn.Linear(cfg.d_model, self.n_slots, bias=False) for _ in range(n_core_effective)
        ])
        self.attn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.ffn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.input_beta = nn.Parameter(torch.full((n_core_effective,), cfg.input_anchor_init))

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        x_anchor = x
        h = x
        total_aux = x.new_tensor(0.0, dtype=torch.float32)
        all_stats: List[Dict[str, torch.Tensor]] = []

        pass_idx = 0
        for loop_idx in range(self.n_loops):
            for p_idx in range(self.n_phys):
                inp_a = h if pass_idx == 0 else (h + self.input_beta[pass_idx] * x_anchor)
                h = h + self.attn_alpha[pass_idx] * self.attns[p_idx](self.attn_norms[pass_idx](inp_a))

                h_flat = h.reshape(B * T, D)
                normed = self.ffn_norms[pass_idx](h_flat)
                logits = self.routers[pass_idx](normed).float()
                probs = F.softmax(logits, dim=-1, dtype=torch.float32)
                topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
                topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(h.dtype)
                bal_loss = _switch_balance_loss(probs, topk_idx, self.n_slots)
                total_aux = total_aux + self.aux_balance_coef * bal_loss

                # Exact executed FFN steps in {0, 1, 2}; zero-slots (e_id >= n_real) do ZERO matmuls!
                token_steps = (topk_idx < self.n_real).float().sum(dim=-1)
                delta = torch.zeros_like(h_flat)
                for e_id in range(self.n_real):
                    mask = (topk_idx == e_id)
                    tok_idx, k_pos = mask.nonzero(as_tuple=True)
                    if tok_idx.numel() == 0:
                        continue
                    d_e = self.experts[p_idx][e_id](normed.index_select(0, tok_idx))
                    w_e = topk_w[tok_idx, k_pos].unsqueeze(-1)
                    delta.index_add_(0, tok_idx, (d_e * w_e).to(delta.dtype))

                h = h + self.ffn_alpha[pass_idx] * delta.view(B, T, D)
                all_stats.append({
                    "token_steps": token_steps.detach().view(B, T),
                    "mean_steps": token_steps.mean().detach(),
                    "router_entropy": _router_entropy(probs).detach(),
                    "bal_loss": bal_loss.detach(),
                })
                pass_idx += 1

        return h, total_aux, all_stats


class WholeBlockDynWidthPerSeqCore(nn.Module):
    """
    Direction 2 (`c1_dyn_width_perseq`): Bug-fixed C1 + Per-Sequence Competitive Dynamic Width (0..6 experts/token).
    Fixes BOTH diagnosed root causes of D2 (`c1_dyn_width`):
      1. Eliminates cross-domain budget hoarding (`fastslow 3.77` vs `zh 1.63`) by enforcing an exact
         per-sequence Top-(2*T) expert quota across each sequence's [T x max_k] candidate pairs =>
         EXACT 2.00 FFN steps/token on EVERY sequence in Zh, En, Math, and FastSlow (12.97 PF)!
      2. Decouples token width-importance (`width_gate` + Straight-Through boundary gradient) from
         pure C1 Softmax semantic routing (`p_k / (p_1 + p_2)` exact C1-consistent scale), preventing
         frequency/norm-inverted gating (`rho = -0.419`).
    """

    def __init__(self, cfg: ModelConfig, n_core_effective: int = 4, n_loops: int = 2, max_k: int = 6):
        super().__init__()
        assert n_core_effective % n_loops == 0
        self.cfg = cfg
        self.n_loops = n_loops
        self.n_phys = n_core_effective // n_loops
        self.n_experts = cfg.n_real_experts * n_loops  # 16 per phys layer => 32 total
        self.top_k = cfg.top_k                         # 2 -> exact 2*T experts per sequence
        self.max_k = min(max_k, self.n_experts)        # 6 concurrent experts max per token
        self.aux_balance_coef = cfg.aux_balance_coef

        self.attns = nn.ModuleList([
            CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
            for _ in range(self.n_phys)
        ])
        self.experts = nn.ModuleList([
            nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_experts)])
            for _ in range(self.n_phys)
        ])
        self.attn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_core_effective)])
        self.routers = nn.ModuleList([
            nn.Linear(cfg.d_model, self.n_experts, bias=False) for _ in range(n_core_effective)
        ])
        # Decoupled per-token width-importance gate (D1-style ST gradient) + learnable rank decay
        self.width_gates = nn.ModuleList([
            nn.Linear(cfg.d_model, 1, bias=True) for _ in range(n_core_effective)
        ])
        init_rank = torch.linspace(0.0, -2.0, self.max_k).unsqueeze(0).repeat(n_core_effective, 1)
        self.rank_bias = nn.Parameter(init_rank)
        self.attn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.ffn_alpha = nn.Parameter(torch.full((n_core_effective,), 1.0 / math.sqrt(n_loops)))
        self.input_beta = nn.Parameter(torch.full((n_core_effective,), cfg.input_anchor_init))
        self.register_buffer("slot_biases", torch.zeros(n_core_effective, self.n_experts))

    def forward(
        self,
        x: torch.Tensor,
        collect_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        x_anchor = x
        h = x
        total_aux = x.new_tensor(0.0, dtype=torch.float32)
        all_stats: List[Dict[str, torch.Tensor]] = []

        pass_idx = 0
        for loop_idx in range(self.n_loops):
            for p_idx in range(self.n_phys):
                inp_a = h if pass_idx == 0 else (h + self.input_beta[pass_idx] * x_anchor)
                h = h + self.attn_alpha[pass_idx] * self.attns[p_idx](self.attn_norms[pass_idx](inp_a))

                normed_3d = self.ffn_norms[pass_idx](h)                        # [B, T, D]
                logits = self.routers[pass_idx](normed_3d).float()             # [B, T, E]
                probs = F.softmax(logits, dim=-1, dtype=torch.float32)         # [B, T, E]
                sel_logits = logits + self.slot_biases[pass_idx].view(1, 1, -1)
                _, topk_idx = torch.topk(sel_logits, k=self.max_k, dim=-1)     # [B, T, K]
                topk_probs = probs.gather(-1, topk_idx)                        # [B, T, K]

                # Decoupled per-sequence competitive budget: exact top (2*T) pairs per sequence!
                g = self.width_gates[pass_idx](normed_3d).float()              # [B, T, 1]
                pair_score = g + self.rank_bias[pass_idx].view(1, 1, self.max_k) + topk_probs
                k_seq = min(self.top_k * T, T * self.max_k)
                flat_scores = pair_score.view(B, T * self.max_k)
                top_scores, flat_sel = torch.topk(flat_scores, k=k_seq, dim=1, sorted=True)
                seq_thresh = top_scores[:, -1:].detach().unsqueeze(-1)         # [B, 1, 1]

                active_flat = torch.zeros((B, T * self.max_k), device=x.device, dtype=torch.bool)
                active_flat.scatter_(1, flat_sel, True)
                active_mask = active_flat.view(B, T, self.max_k)               # [B, T, K]
                act_counts = active_mask.float().sum(dim=-1)                   # [B, T] in 0..max_k, exact mean 2.00

                # Straight-Through gate multiplier (exact 1.0 forward, clean boundary gradient backward)
                sig_pair = torch.sigmoid((pair_score - seq_thresh).clamp(-10.0, 10.0))
                st_pair = 1.0 + (sig_pair - sig_pair.detach())

                # C1-consistent semantic weight scale: at m=2, sum(w)==1.0 identical to C1!
                denom = topk_probs[:, :, :2].sum(dim=-1, keepdim=True).clamp_min(1e-6)
                w_pair = ((topk_probs / denom) * st_pair).to(h.dtype)

                # Load-balancing loss over active selections + gentle dead-expert guard
                one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).float() * active_mask.unsqueeze(-1).float()
                total_act = active_mask.float().sum().clamp_min(1.0)
                f = one_hot.sum(dim=(0, 1, 2)) / total_act
                P = probs.mean(dim=(0, 1))
                bal_loss = self.n_experts * torch.sum(f * P)
                total_aux = total_aux + self.aux_balance_coef * bal_loss

                if self.training:
                    with torch.no_grad():
                        self.slot_biases[pass_idx].add_(0.03 * (1.0 / self.n_experts - f))
                        self.slot_biases[pass_idx].sub_(self.slot_biases[pass_idx].mean()).clamp_(-1.0, 1.0)

                # Sparse parallel dispatch over the 16 experts
                normed_flat = normed_3d.reshape(B * T, D)
                topk_idx_flat = topk_idx.reshape(B * T, self.max_k)
                active_flat_2d = active_mask.reshape(B * T, self.max_k)
                w_flat = w_pair.reshape(B * T, self.max_k)

                delta = torch.zeros_like(normed_flat)
                for e_id in range(self.n_experts):
                    mask = (topk_idx_flat == e_id) & active_flat_2d
                    tok_idx, k_pos = mask.nonzero(as_tuple=True)
                    if tok_idx.numel() == 0:
                        continue
                    d_e = self.experts[p_idx][e_id](normed_flat.index_select(0, tok_idx))
                    w_e = w_flat[tok_idx, k_pos].unsqueeze(-1)
                    delta.index_add_(0, tok_idx, (d_e * w_e).to(delta.dtype))

                h = h + self.ffn_alpha[pass_idx] * delta.view(B, T, D)
                all_stats.append({
                    "token_steps": act_counts.detach(),
                    "mean_steps": act_counts.mean().detach(),
                    "router_entropy": _router_entropy(probs.reshape(B * T, self.n_experts)).detach(),
                    "bal_loss": bal_loss.detach(),
                })
                pass_idx += 1

        return h, total_aux, all_stats


class SpectrumLoopLM(nn.Module):
    """Complete causal language model for Spectrum-Loop MoE experiments."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.n_layers >= 3, "Need at least Prelude + 1 Core + Coda"
        self.n_core = cfg.n_layers - 2

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = DenseBlock(cfg)
        if cfg.arch == "c1_block_loop":
            self.core = WholeBlockLoopedCore(cfg, n_core_effective=self.n_core, n_loops=2)
            self.core_layers = None
        elif cfg.arch == "c1e2_combo":
            self.core = WholeBlockHeteroLoopedCore(cfg, n_core_effective=self.n_core, n_loops=2)
            self.core_layers = None
        elif cfg.arch == "c1_dyn_width":
            self.core = WholeBlockDynWidthCore(cfg, n_core_effective=self.n_core, n_loops=2, max_k=6)
            self.core_layers = None
        elif cfg.arch == "c1_block_early_exit":
            self.core = WholeBlockEarlyExitCore(cfg, use_dyn_width=False)
            self.core_layers = None
        elif cfg.arch == "c1_2d_width_depth":
            self.core = WholeBlockEarlyExitCore(cfg, use_dyn_width=True, max_k=6)
            self.core_layers = None
        elif cfg.arch == "c1c2_loop_skip":
            self.core = WholeBlockLoopSkipCore(cfg, n_core_effective=self.n_core, n_loops=2)
            self.core_layers = None
        elif cfg.arch == "c1_dyn_width_perseq":
            self.core = WholeBlockDynWidthPerSeqCore(cfg, n_core_effective=self.n_core, n_loops=2, max_k=6)
            self.core_layers = None
        else:
            self.core = None
            self.core_layers = nn.ModuleList([MoEBlock(cfg) for _ in range(self.n_core)])
        self.coda = DenseBlock(cfg)
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Restore custom ACT halt-head negative bias after global _init_weights zeroed Linear biases
        if self.core_layers is not None:
            for blk in self.core_layers:
                moe = blk.moe
                if hasattr(moe, "halt_heads"):
                    for hh in moe.halt_heads:
                        nn.init.constant_(hh.bias, cfg.act_halt_bias_init)
                if hasattr(moe, "halt_head"):
                    init_b = -1.2 if moe.arch == "e4_act_inter_v2" else cfg.act_halt_bias_init
                    nn.init.constant_(moe.halt_head.bias, init_b)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        return {"total": total, "non_emb": total - emb, "emb": emb}

    def estimate_flops_per_token(self, mean_core_ffn_steps: float) -> float:
        """
        Forward+Backward (3x forward) matmul FLOPs per token, accounting for exact executed FFN steps.
        """
        c = self.cfg
        d = c.d_model
        T = c.max_seq_len
        # Per attention layer forward: 4 linear projections (8*d^2) + causal SDPA (2*T*d)
        attn_fwd_per_layer = 8.0 * d * d + 2.0 * T * d
        attn_fwd = c.n_layers * attn_fwd_per_layer
        # Prelude + Coda dense SwiGLU forward: 2 * 3 * d * d_ff_dense each
        dense_ffn_fwd = 2.0 * (6.0 * d * c.d_ff_dense)
        # Core MoE SwiGLU forward: n_core * mean_core_ffn_steps * (6 * d * d_ff)
        core_ffn_fwd = self.n_core * mean_core_ffn_steps * (6.0 * d * c.d_ff)
        # LM head forward: 2 * d * vocab_size
        head_fwd = 2.0 * d * c.vocab_size
        total_fwd = attn_fwd + dense_ffn_fwd + core_ffn_fwd + head_fwd
        return 3.0 * total_fwd  # standard fwd + bwd multiplier

    def set_e3a_temp(self, temp: float) -> None:
        if self.core_layers is not None:
            for blk in self.core_layers:
                if blk.moe.arch == "e3a_learnable_depth":
                    blk.moe.temp = temp

    def set_ponder_warmup_scale(self, scale: float) -> None:
        if self.core_layers is not None:
            for blk in self.core_layers:
                if hasattr(blk.moe, "ponder_warmup_scale"):
                    blk.moe.ponder_warmup_scale = scale

    def freeze_e3a(self) -> List[List[int]]:
        frozen = []
        if self.core_layers is not None:
            for blk in self.core_layers:
                if blk.moe.arch == "e3a_learnable_depth":
                    frozen.append(blk.moe.freeze_e3a_depths())
        return frozen

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        collect_diag: bool = False,
    ) -> Dict[str, object]:
        x = self.tok_emb(input_ids)
        x = self.prelude(x)

        total_aux = x.new_tensor(0.0, dtype=torch.float32)
        layer_stats: List[Dict[str, torch.Tensor]] = []

        if self.core is not None:
            x, aux, layer_stats = self.core(x, collect_diag=collect_diag)
            total_aux = total_aux + aux
        else:
            for blk in self.core_layers:
                x, aux, st = blk(x, collect_diag=collect_diag)
                total_aux = total_aux + aux
                layer_stats.append(st)

        x = self.coda(x)
        logits = self.lm_head(self.final_norm(x))

        ntp_loss = None
        total_loss = None
        if targets is not None:
            ntp_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            total_loss = ntp_loss + total_aux / max(1, len(layer_stats))

        mean_steps = torch.stack([s["mean_steps"] for s in layer_stats]).mean()
        mean_ent = torch.stack([s["router_entropy"] for s in layer_stats]).mean()
        depth_map = torch.stack([s["token_steps"] for s in layer_stats], dim=-1)  # [B, T, n_core]

        return {
            "logits": logits,
            "ntp_loss": ntp_loss,
            "aux_loss": total_aux / max(1, len(layer_stats)),
            "loss": total_loss,
            "mean_ffn_steps": mean_steps,
            "router_entropy": mean_ent,
            "depth_map": depth_map,
            "layer_stats": layer_stats,
        }


if __name__ == "__main__":
    # Quick self-test verifying exact parameter & FFN step parity across all architectures
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T = 4, 64
    x = torch.randint(0, 16384, (B, T), device=device)
    y = torch.randint(0, 16384, (B, T), device=device)
    for arch in [
        "c0_vanilla_moe",
        "c1_block_loop",
        "c1e2_combo",
        "c2_moe_pp",
        "e2_hetero_intra",
        "e2_hetero_rand",
        "e3a_learnable_depth",
        "e3b_dynamic_intra",
        "e3b_dynamic_inter",
        "e4_act_intra_auto",
        "e4_act_intra_free",
        "e4_act_inter_auto",
    ]:
        cfg = ModelConfig(arch=arch)
        m = SpectrumLoopLM(cfg).to(device)
        out = m(x, y, collect_diag=True)
        out["loss"].backward()
        p = m.count_parameters()
        print(
            f"{arch:22s} | params={p['total']/1e6:5.2f}M | "
            f"mean_steps={out['mean_ffn_steps'].item():.3f} | "
            f"loss={out['ntp_loss'].item():.3f} | ent={out['router_entropy'].item():.2f}"
        )
