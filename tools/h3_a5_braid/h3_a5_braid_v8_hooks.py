"""Clean v8 Hookless SP8 Block Dispatch (100% Dense FA + exact AdaLN v2 + m1/m43).

Supports:
  adaln_mode:   "mindiesd_fused" | "exact_torch" | "triton_ub_v2"
  attn_backend: "c8v16" | "c8v16_m1bf16" | "m43_dense_hif8_m1bf16"
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch_npu

from h3_a5_braid_ops import BraidStepState, DualBankHybridLinear, FP8, MXFP8Linear, fused_swiglu_mx
from h3_a5_braid_v2_hooks import _a2a_after, _a2a_before, fused_qk_norm_rope
from h3_v8_dense_ops import adaln_indexed_triton_ub_v2, dense_attention_v8, gate_rms_norm_indexed_triton_ub_v2


def _norm1_qkv(blk, x, shift, scale, idx, to_q, to_k, to_v, heads, adaln_mode, mindiesd_fn, stats, qkv_mx8, scale_alg=1):
    if adaln_mode == "mindiesd_fused" and qkv_mx8 and mindiesd_fn is not None and idx.dtype in (torch.int32, torch.int64):
        stats["norm1_mindiesd_calls"] += 1
        i32 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
        n1q, n1s = mindiesd_fn(x[0], blk.norm1.weight, shift, scale, i32, eps=float(blk.norm1.eps), dst_type="float8_e4m3fn")
        return (to_q.forward_prequant(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_k.forward_prequant(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_v.forward_prequant(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)))
    if adaln_mode == "triton_ub_v2":
        stats["norm1_triton_ub_calls"] += 1
        n1 = adaln_indexed_triton_ub_v2(x, blk.norm1.weight, shift, scale, idx, eps=float(blk.norm1.eps))
    else:
        stats["norm1_exact_calls"] += 1
        n1 = blk.norm1(x) * (1.0 + scale.index_select(0, idx)) + shift.index_select(0, idx)
    if qkv_mx8:
        n1q, n1s = torch_npu.npu_dynamic_mx_quant(
            n1.reshape(-1, n1.shape[-1]), axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=scale_alg,
        )
        return (to_q.forward_prequant(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_k.forward_prequant(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_v.forward_prequant(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)))
    if all(isinstance(m, DualBankHybridLinear) and m.can_prequant_fp8() for m in (to_q, to_k, to_v)):
        n1q, n1s = torch_npu.npu_dynamic_mx_quant(
            n1.reshape(-1, n1.shape[-1]), axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=scale_alg,
        )
        return (to_q.forward_prequant_fp8(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_k.forward_prequant_fp8(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_v.forward_prequant_fp8(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)))
    if all(isinstance(m, DualBankHybridLinear) and m.can_prequant_int8() for m in (to_q, to_k, to_v)):
        n1q, n1s = torch_npu.npu_dynamic_quant(n1.reshape(-1, n1.shape[-1]))
        return (to_q.forward_prequant_int8(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_k.forward_prequant_int8(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)),
                to_v.forward_prequant_int8(n1q, n1s, x.shape, x.dtype).unflatten(-1, (heads, -1)))
    return (to_q(n1).unflatten(-1, (heads, -1)), to_k(n1).unflatten(-1, (heads, -1)), to_v(n1).unflatten(-1, (heads, -1)))


def install_v8_block_hooks(
    dit: nn.Module, cfg: Any, state: BraidStepState,
    scale_alg: int = 1, adaln_mode: str = "triton_ub_v2", attn_backend: str = "c8v16_m1bf16",
    use_fused_gate_norm2: bool = False,
) -> Dict[str, Any]:
    if not getattr(dit, "_braid_step_hooked", False):
        dit.register_forward_hook(lambda _m, _i, _o: state.set_step(state.current_step + 1))
        dit._braid_step_hooked = True
    mindiesd_fn = None
    if adaln_mode == "mindiesd_fused":
        try:
            import mindiesd
            mindiesd_fn = getattr(mindiesd, "rms_norm_indexed_scale_shift_dynamic_mx_quant", None)
        except Exception:
            mindiesd_fn = None
    stats = {"blocks_patched": 0, "attn_calls": 0, "triton_qkr_calls": 0, "swiglu_mx_calls": 0,
             "norm1_mindiesd_calls": 0, "norm1_triton_ub_calls": 0, "norm1_exact_calls": 0, "gate_norm2_ub_calls": 0}
    tail, anchors, h128 = int(cfg.attn_bf16_tail_steps), tuple(cfg.bf16_attn_anchor_blocks), tuple(cfg.stem_h128_blocks)
    for bidx, blk in enumerate(dit.transformer_blocks):
        attn, ff = getattr(blk, "attn", None), getattr(blk, "ff", None)
        if attn is None or ff is None or not hasattr(ff, "net") or len(ff.net) < 3:
            continue
        fc1, down = getattr(ff.net[0], "proj", None), ff.net[2]
        to_q, to_k, to_v = attn.to_q, attn.to_k, attn.to_v
        to_out = attn.to_out[0] if hasattr(attn, "to_out") else None
        if not all(isinstance(m, (MXFP8Linear, DualBankHybridLinear)) for m in (fc1, down, to_q, to_k, to_v, to_out)):
            continue
        qkv_mx8 = all(isinstance(m, MXFP8Linear) for m in (to_q, to_k, to_v))
        f1m, dm = isinstance(fc1, MXFP8Linear), isinstance(down, MXFP8Linear)
        orig = blk.forward
        def _fwd(hs, temb, idx, rope, mask=None, _b=bidx, _blk=blk, _attn=attn, _q=to_q, _k=to_k, _v=to_v,
                 _o=to_out, _f1=fc1, _dn=down, _orig=orig, _qm=qkv_mx8, _f1m=f1m, _dm=dm):
            if (hs.ndim != 3 or hs.shape[0] != 1 or hs.dtype != torch.bfloat16 or idx is None
                    or idx.numel() != hs.shape[1] or _blk.training or mask is not None or rope is None):
                return _orig(hs, temb, idx, rope, mask)
            pm = getattr(_attn, "parallel_manager", None)
            sp = pm.sp_size if pm is not None else 1
            sh, sc, gt, shf, scf, gtf = _blk.adaln_proj(temb)
            q, k, v = _norm1_qkv(_blk, hs, sh, sc, idx, _q, _k, _v, _attn.heads, adaln_mode, mindiesd_fn, stats, _qm, scale_alg)
            if rope[0].shape == (q.shape[1], 96):
                stats["triton_qkr_calls"] += 1
                q, k = fused_qk_norm_rope(q, k, _attn.norm_q, _attn.norm_k, rope[0], rope[1])
            else:
                from x_diffusers.framework.transformer.minimax_h3 import _rope_minimax_h3
                q, k = _rope_minimax_h3(_attn.norm_q(q), _attn.norm_k(k), *rope)
            if sp > 1:
                q, k, v = _a2a_before(q, pm.sp_group, sp), _a2a_before(k, pm.sp_group, sp), _a2a_before(v, pm.sp_group, sp)
            else:
                q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            stats["attn_calls"] += 1
            ao = dense_attention_v8(q, k, v, 128.0 ** -0.5, q.shape[1], attn_backend,
                                    state.current_step, _b, cfg.eval_steps, anchors, tail, h128)
            ao = _a2a_after(ao.type_as(q), pm.sp_group, sp) if sp > 1 else ao.transpose(1, 2).flatten(2, 3).type_as(q)
            bo = _o(ao)
            if use_fused_gate_norm2 and hs.shape[-1] == 5376:
                stats["gate_norm2_ub_calls"] += 1
                res, n2 = gate_rms_norm_indexed_triton_ub_v2(hs, bo, gt, _blk.norm2.weight, shf, scf, idx, float(_blk.norm2.eps))
            else:
                res = hs + gt.index_select(0, idx) * bo
                n2 = (adaln_indexed_triton_ub_v2(res, _blk.norm2.weight, shf, scf, idx, float(_blk.norm2.eps))
                      if adaln_mode == "triton_ub_v2"
                      else _blk.norm2(res) * (1.0 + scf.index_select(0, idx)) + shf.index_select(0, idx))
            if _f1m:
                nq, ns = torch_npu.npu_dynamic_mx_quant(n2.reshape(-1, n2.shape[-1]), axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=scale_alg)
                u = _f1.forward_prequant(nq, ns, n2.shape, res.dtype)
            elif isinstance(_f1, DualBankHybridLinear) and _f1.can_prequant_fp8():
                nq, ns = torch_npu.npu_dynamic_mx_quant(n2.reshape(-1, n2.shape[-1]), axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=scale_alg)
                u = _f1.forward_prequant_fp8(nq, ns, n2.shape, res.dtype)
            else:
                u = _f1(n2)
            if _dm:
                stats["swiglu_mx_calls"] += 1
                hq, hs_ = fused_swiglu_mx(u.reshape(-1, u.shape[-1]), dim=-1, dst_type=FP8, activate_left=False, scale_alg=scale_alg)
                return res + gtf.index_select(0, idx) * _dn.forward_prequant(hq, hs_, (*u.shape[:-1], _dn.in_features), res.dtype)
            if isinstance(_dn, DualBankHybridLinear) and _dn.can_prequant_fp8():
                stats["swiglu_mx_calls"] += 1
                hq, hs_ = fused_swiglu_mx(u.reshape(-1, u.shape[-1]), dim=-1, dst_type=FP8, activate_left=False, scale_alg=scale_alg)
                return res + gtf.index_select(0, idx) * _dn.forward_prequant_fp8(hq, hs_, (*u.shape[:-1], _dn.in_features), res.dtype)
            uh, ug = u.chunk(2, dim=-1)
            return res + gtf.index_select(0, idx) * _dn(uh * torch.nn.functional.silu(ug))
        blk.forward = _fwd
        stats["blocks_patched"] += 1
    return stats
