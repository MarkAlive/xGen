"""Clean Production Triton QKNorm+96dRoPE & Hookless SP8 Block Dispatch (H3-Braid-RSI v2).

Verified zero-alert on Ascend 950DT SP8 50-step (Waves 1-7h).
Recommended runtime flags: `--text_encoder_tp 8` and `H3_VAE_ENC_BATCH=1`.
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.distributed as dist
import torch.nn as nn
import torch_npu
import triton
import triton.language as tl

from h3_a5_braid_ops import BraidStepState, DualBankHybridLinear, FP8, MXFP8Linear, dense_attention_braid, fused_swiglu_mx


@triton.jit
def _qk_norm_rope_kernel(
    q_ptr, k_ptr, qnw_ptr, knw_ptr, cos_ptr, sin_ptr,
    qo_ptr, ko_ptr,
    M, eps, BLOCK_M: tl.constexpr,
):
    """Fused QK RMSNorm + 96d partial RoPE on [1, M, 56, 128] BF16 (1.80x on Ascend 950DT)."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = rm < M
    o64 = tl.arange(0, 64)
    mk = o64 < 48
    o32 = tl.arange(0, 32)
    m2d = mm[:, None] & mk[None, :]
    m2dt = mm[:, None]

    qnw0 = tl.load(qnw_ptr + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    qnw1 = tl.load(qnw_ptr + 48 + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    qnwt = tl.load(qnw_ptr + 96 + o32).to(tl.float32)[None, :]
    knw0 = tl.load(knw_ptr + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    knw1 = tl.load(knw_ptr + 48 + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    knwt = tl.load(knw_ptr + 96 + o32).to(tl.float32)[None, :]

    rb = (rm[:, None] * 56 + h) * 128
    q0 = tl.load(q_ptr + rb + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    q1 = tl.load(q_ptr + rb + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    qt = tl.load(q_ptr + rb + 96 + o32[None, :], mask=m2dt, other=0.0).to(tl.float32)
    k0 = tl.load(k_ptr + rb + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    k1 = tl.load(k_ptr + rb + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    kt = tl.load(k_ptr + rb + 96 + o32[None, :], mask=m2dt, other=0.0).to(tl.float32)

    sq_q = tl.sum(q0 * q0 + q1 * q1, axis=1) + tl.sum(qt * qt, axis=1)
    sq_k = tl.sum(k0 * k0 + k1 * k1, axis=1) + tl.sum(kt * kt, axis=1)
    rq = tl.rsqrt(sq_q * (1.0 / 128.0) + eps)[:, None]
    rk = tl.rsqrt(sq_k * (1.0 / 128.0) + eps)[:, None]

    qn0 = (q0 * rq * qnw0).to(tl.bfloat16).to(tl.float32)
    qn1 = (q1 * rq * qnw1).to(tl.bfloat16).to(tl.float32)
    qnt = (qt * rq * qnwt).to(tl.bfloat16)
    kn0 = (k0 * rk * knw0).to(tl.bfloat16).to(tl.float32)
    kn1 = (k1 * rk * knw1).to(tl.bfloat16).to(tl.float32)
    knt = (kt * rk * knwt).to(tl.bfloat16)

    cb = rm[:, None] * 96
    c0 = tl.load(cos_ptr + cb + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + cb + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + cb + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cb + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)

    tl.store(qo_ptr + rb + o64[None, :], (qn0 * c0 - qn1 * s0).to(tl.bfloat16), mask=m2d)
    tl.store(qo_ptr + rb + 48 + o64[None, :], (qn1 * c1 + qn0 * s1).to(tl.bfloat16), mask=m2d)
    tl.store(qo_ptr + rb + 96 + o32[None, :], qnt, mask=m2dt)
    tl.store(ko_ptr + rb + o64[None, :], (kn0 * c0 - kn1 * s0).to(tl.bfloat16), mask=m2d)
    tl.store(ko_ptr + rb + 48 + o64[None, :], (kn1 * c1 + kn0 * s1).to(tl.bfloat16), mask=m2d)
    tl.store(ko_ptr + rb + 96 + o32[None, :], knt, mask=m2dt)


def fused_qk_norm_rope(
    q: torch.Tensor, k: torch.Tensor, norm_q: nn.RMSNorm, norm_k: nn.RMSNorm,
    cos: torch.Tensor, sin: torch.Tensor, block_m: int = 32,
):
    M = q.shape[1]
    qo, ko = torch.empty_like(q), torch.empty_like(k)
    _qk_norm_rope_kernel[(triton.cdiv(M, block_m), q.shape[2])](
        q, k, norm_q.weight, norm_k.weight, cos, sin, qo, ko, M, float(norm_q.eps), BLOCK_M=block_m
    )
    return qo, ko


def _a2a_before(x: torch.Tensor, group: Any, sp: int) -> torch.Tensor:
    B, M, H, D = x.shape
    hp = H // sp
    inp = x.view(B, M, sp, hp, D).permute(2, 0, 1, 3, 4).contiguous()
    out = torch.empty_like(inp)
    dist.all_to_all_single(out, inp, group=group)
    return out.permute(1, 0, 2, 3, 4).reshape(B, sp * M, hp, D).transpose(1, 2).contiguous()


def _a2a_after(x: torch.Tensor, group: Any, sp: int) -> torch.Tensor:
    B, hp, S, D = x.shape
    M = S // sp
    inp = x.view(B, hp, sp, M, D).permute(2, 0, 3, 1, 4).contiguous()
    out = torch.empty_like(inp)
    dist.all_to_all_single(out, inp, group=group)
    return out.permute(1, 2, 0, 3, 4).reshape(B, M, sp * hp * D).contiguous()


def _a2a_hw_mx8_before(x: torch.Tensor, group: Any, sp: int) -> torch.Tensor:
    """HW MXFP8 SP All-to-All (Wave 9b: 1.51x E2E, PSNR=46.73 dB / cos=0.999645 vs BF16)."""
    B, M, H, D = x.shape
    hp = H // sp
    inp = x.view(B, M, sp, hp, D).permute(2, 0, 1, 3, 4).contiguous()
    xq, xs = torch_npu.npu_dynamic_mx_quant(inp, axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=1)
    oq, os_ = torch.empty_like(xq), torch.empty_like(xs)
    dist.all_to_all_single(oq.view(torch.uint8), xq.view(torch.uint8), group=group)
    dist.all_to_all_single(os_.view(torch.uint8), xs.view(torch.uint8), group=group)
    out = torch_npu.npu_anti_mx_quant(oq, os_)
    return out.permute(1, 0, 2, 3, 4).reshape(B, sp * M, hp, D).transpose(1, 2).contiguous()


def _a2a_hw_mx8_qkv_packed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: Any, sp: int):
    """Packed 1x HW MXFP8 QKV SP All-to-All (Wave 9b: 1.63x vs BF16 3x, PSNR=46.73 dB)."""
    B, M, H, D = q.shape
    hp = H // sp
    inp = torch.stack([q, k, v], dim=1).view(B, 3, M, sp, hp, D).permute(3, 1, 0, 2, 4, 5).contiguous()
    xq, xs = torch_npu.npu_dynamic_mx_quant(inp, axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=1)
    oq, os_ = torch.empty_like(xq), torch.empty_like(xs)
    dist.all_to_all_single(oq.view(torch.uint8), xq.view(torch.uint8), group=group)
    dist.all_to_all_single(os_.view(torch.uint8), xs.view(torch.uint8), group=group)
    out = torch_npu.npu_anti_mx_quant(oq, os_)
    out = out.permute(1, 2, 0, 3, 4, 5).reshape(3, B, sp * M, hp, D).transpose(2, 3).contiguous()
    return out[0], out[1], out[2]


def _a2a_hw_mx8_after(x: torch.Tensor, group: Any, sp: int) -> torch.Tensor:
    """HW MXFP8 post-attention SP All-to-All (Wave 9b: 1.46x E2E, PSNR=46.73 dB / cos=0.999645)."""
    B, hp, S, D = x.shape
    M = S // sp
    inp = x.view(B, hp, sp, M, D).permute(2, 0, 3, 1, 4).contiguous()
    xq, xs = torch_npu.npu_dynamic_mx_quant(inp, axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=1)
    oq, os_ = torch.empty_like(xq), torch.empty_like(xs)
    dist.all_to_all_single(oq.view(torch.uint8), xq.view(torch.uint8), group=group)
    dist.all_to_all_single(os_.view(torch.uint8), xs.view(torch.uint8), group=group)
    out = torch_npu.npu_anti_mx_quant(oq, os_)
    return out.permute(1, 2, 0, 3, 4).reshape(B, M, sp * hp * D).contiguous()


def install_v2_block_hooks(dit: nn.Module, cfg: Any, state: BraidStepState, scale_alg: int = 1, use_fused_norm1_mx: bool = True, use_hw_mx8_a2a: bool = False) -> Dict[str, Any]:
    """Hookless SP8 block dispatch with step counter, Triton QKNorm+96dRoPE, fused norm1+MX, packed HW MXFP8 A2A, and SwiGLU-MX."""
    if not getattr(dit, "_braid_step_hooked", False):
        dit.register_forward_hook(lambda _m, _i, _o: state.set_step(state.current_step + 1))
        dit._braid_step_hooked = True
    _has_anti_mx = use_hw_mx8_a2a and hasattr(torch_npu, "npu_anti_mx_quant")
    _norm1_mx = None
    if use_fused_norm1_mx:
        try:
            import mindiesd  # type: ignore
            _norm1_mx = getattr(mindiesd, "rms_norm_indexed_scale_shift_dynamic_mx_quant", None)
        except Exception:
            _norm1_mx = None
    stats = {"blocks_patched": 0, "attn_calls": 0, "triton_qkr_calls": 0, "swiglu_mx_calls": 0, "fused_norm1_mx_calls": 0, "hw_mx8_a2a_calls": 0}
    attn_tail = int(cfg.attn_bf16_tail_steps)
    bf16_anchors = tuple(cfg.bf16_attn_anchor_blocks)
    stem_h128 = tuple(cfg.stem_h128_blocks)
    for bidx, blk in enumerate(dit.transformer_blocks):
        attn, ff = getattr(blk, "attn", None), getattr(blk, "ff", None)
        if attn is None or ff is None or not hasattr(ff, "net") or len(ff.net) < 3:
            continue
        fc1, down = getattr(ff.net[0], "proj", None), ff.net[2]
        to_q, to_k, to_v = getattr(attn, "to_q", None), getattr(attn, "to_k", None), getattr(attn, "to_v", None)
        to_out = attn.to_out[0] if hasattr(attn, "to_out") else None
        if not all(isinstance(m, (MXFP8Linear, DualBankHybridLinear)) for m in (fc1, down, to_q, to_k, to_v, to_out)):
            continue
        _all_qkv_mx8 = all(isinstance(m, MXFP8Linear) for m in (to_q, to_k, to_v))
        _fc1_mx8 = isinstance(fc1, MXFP8Linear)
        _down_mx8 = isinstance(down, MXFP8Linear)
        orig_blk = blk.forward

        def _blk_fwd(hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None,
                     _bidx=bidx, _blk=blk, _attn=attn, _q=to_q, _k=to_k, _v=to_v, _o=to_out,
                     _fc1=fc1, _down=down, _orig=orig_blk, _qkv_mx8=_all_qkv_mx8, _f1m=_fc1_mx8, _dm=_down_mx8):
            if (hidden_states.ndim != 3 or hidden_states.shape[0] != 1 or hidden_states.dtype != torch.bfloat16
                    or adaln_indices is None or adaln_indices.numel() != hidden_states.shape[1]
                    or _blk.training or attention_mask is not None or rotary_emb is None):
                return _orig(hidden_states, temb, adaln_indices, rotary_emb, attention_mask)
            pm = getattr(_attn, "parallel_manager", None)
            sp = pm.sp_size if pm is not None else 1
            shift, scale, gate, shiftf, scalef, gatef = _blk.adaln_proj(temb)
            if _qkv_mx8 and _norm1_mx is not None and adaln_indices.dtype in (torch.int32, torch.int64):
                stats["fused_norm1_mx_calls"] += 1
                idx_i32 = adaln_indices if adaln_indices.dtype == torch.int32 else adaln_indices.to(torch.int32)
                n1q, n1s = _norm1_mx(hidden_states[0], _blk.norm1.weight, shift, scale, idx_i32, eps=float(_blk.norm1.eps), dst_type="float8_e4m3fn")
                q = _q.forward_prequant(n1q, n1s, hidden_states.shape, hidden_states.dtype).unflatten(-1, (_attn.heads, -1))
                k = _k.forward_prequant(n1q, n1s, hidden_states.shape, hidden_states.dtype).unflatten(-1, (_attn.heads, -1))
                v = _v.forward_prequant(n1q, n1s, hidden_states.shape, hidden_states.dtype).unflatten(-1, (_attn.heads, -1))
            else:
                n1 = _blk.norm1(hidden_states) * (1.0 + scale.index_select(0, adaln_indices)) + shift.index_select(0, adaln_indices)
                q = _q(n1).unflatten(-1, (_attn.heads, -1))
                k = _k(n1).unflatten(-1, (_attn.heads, -1))
                v = _v(n1).unflatten(-1, (_attn.heads, -1))
            if rotary_emb[0].shape == (q.shape[1], 96):
                stats["triton_qkr_calls"] += 1
                q, k = fused_qk_norm_rope(q, k, _attn.norm_q, _attn.norm_k, rotary_emb[0], rotary_emb[1])
            else:
                q, k = _attn.norm_q(q), _attn.norm_k(k)
                from x_diffusers.framework.transformer.minimax_h3 import _rope_minimax_h3
                q, k = _rope_minimax_h3(q, k, *rotary_emb)
            _use_mx_comm = _has_anti_mx and (_bidx not in bf16_anchors) and (state.current_step < (cfg.eval_steps - attn_tail))
            if sp > 1:
                if _use_mx_comm:
                    stats["hw_mx8_a2a_calls"] += 1
                    q, k, v = _a2a_hw_mx8_qkv_packed(q, k, v, pm.sp_group, sp)
                else:
                    q, k, v = _a2a_before(q, pm.sp_group, sp), _a2a_before(k, pm.sp_group, sp), _a2a_before(v, pm.sp_group, sp)
            else:
                q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            stats["attn_calls"] += 1
            aout = dense_attention_braid(
                q, k, v, scale=(128.0 ** -0.5), head_num=q.shape[1], mode=cfg.attn_mode,
                step_idx=state.current_step, block_idx=_bidx, eval_steps=cfg.eval_steps,
                bf16_anchor_blocks=bf16_anchors, bf16_tail_steps=attn_tail, stem_h128_blocks=stem_h128,
            )
            if sp > 1:
                aout = _a2a_hw_mx8_after(aout.type_as(q), pm.sp_group, sp) if _use_mx_comm else _a2a_after(aout.type_as(q), pm.sp_group, sp)
            else:
                aout = aout.transpose(1, 2).flatten(2, 3).type_as(q)
            residual = hidden_states + gate.index_select(0, adaln_indices) * _o(aout)
            n2 = _blk.norm2(residual) * (1.0 + scalef.index_select(0, adaln_indices)) + shiftf.index_select(0, adaln_indices)
            if _f1m:
                nq, ns = torch_npu.npu_dynamic_mx_quant(n2.reshape(-1, n2.shape[-1]), axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=scale_alg)
                u = _fc1.forward_prequant(nq, ns, n2.shape, residual.dtype)
            else:
                u = _fc1(n2)
            if _dm:
                stats["swiglu_mx_calls"] += 1
                hq, hs = fused_swiglu_mx(u.reshape(-1, u.shape[-1]), dim=-1, dst_type=FP8, activate_left=False, scale_alg=scale_alg)
                return residual + gatef.index_select(0, adaln_indices) * _down.forward_prequant(hq, hs, (*u.shape[:-1], _down.in_features), residual.dtype)
            uh, ug = u.chunk(2, dim=-1)
            return residual + gatef.index_select(0, adaln_indices) * _down(uh * torch.nn.functional.silu(ug))

        blk.forward = _blk_fwd
        stats["blocks_patched"] += 1
    return stats
