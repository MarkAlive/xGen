"""Adaptive Damped TaylorSeer / TeaCache Mid-Trajectory Step-Cache for H3 SP8 50-step."""
from __future__ import annotations

from typing import Any, Dict, Set
import torch


def install_mid_trajectory_step_cache(
    dit: torch.nn.Module,
    state: Any,
    opts: Dict[str, Any],
) -> Dict[str, Any]:
    """Wrap transformer_blocks so mid-trajectory steps reuse previous residual delta across SP8.

    All 8 SP ranks synchronize skip decisions via `all_reduce(MAX)` on the strided input delta.
    """
    mode = str(opts.get("step_cache_mode", "none"))
    if mode == "none" or not hasattr(dit, "transformer_blocks"):
        return {"enabled": False, "mode": "none", "skipped": 0, "computed": 0, "skipped_steps": []}

    raw_skips = [int(s) for s in opts.get("skip_steps", [])]
    safe_skips: Set[int] = {s for s in raw_skips if 4 <= s <= 45}
    min_step = int(opts.get("tc_min_step", 5))
    max_step = int(opts.get("tc_max_step", 44))
    tc_thresh = float(opts.get("tc_thresh", 0.35))
    tc_max_consec = int(opts.get("tc_max_consec", 3))
    taylor_alpha = float(opts.get("taylor_alpha", 0.20))
    stats: Dict[str, Any] = {
        "enabled": True, "mode": mode, "skipped": 0, "computed": 0,
        "skipped_steps": [], "prev_in": None, "prev_delta": None, "prev2_delta": None,
        "prev_step": -1, "prev2_step": -1, "consec": 0, "skip_active": False, "accum_delta": 0.0,
        "taylor_alpha": taylor_alpha,
    }
    blocks = list(dit.transformer_blocks)
    n_blk = len(blocks)
    if n_blk == 0:
        return stats

    def _should_skip(step_idx: int, x: torch.Tensor) -> bool:
        if step_idx < min_step or step_idx > max_step or stats["prev_delta"] is None:
            return False
        if mode == "fixed":
            return step_idx in safe_skips
        if mode == "adaptive":
            if stats["consec"] >= tc_max_consec or stats["prev_in"] is None:
                return False
            xs = x[:, ::8, ::8].float()
            ps = stats["prev_in"][:, ::8, ::8].float()
            rel = (xs - ps).abs().mean() / (ps.abs().mean().clamp_min(1e-6))
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(rel, op=torch.distributed.ReduceOp.MAX)
            rval = float(rel.item())
            if stats["accum_delta"] + rval < tc_thresh:
                stats["accum_delta"] += rval
                return True
            stats["accum_delta"] = 0.0
            return False
        return False

    for i, blk in enumerate(blocks):
        _orig = blk.forward
        if i == 0:
            def _b0(hidden_states, *a, _o=_orig, **kw):
                s = int(state.current_step)
                if s == 0:
                    stats.update(prev_in=None, prev_delta=None, prev2_delta=None, prev_step=-1, prev2_step=-1, consec=0, accum_delta=0.0)
                if _should_skip(s, hidden_states):
                    stats["skip_active"] = True
                    stats["consec"] += 1
                    stats["skipped"] += 1
                    stats["skipped_steps"].append(s)
                    pred = stats["prev_delta"]
                    if taylor_alpha > 0.0 and stats["prev2_delta"] is not None and stats["prev_step"] > stats["prev2_step"] >= 0:
                        ratio = min(float(s - stats["prev_step"]) / float(max(1, stats["prev_step"] - stats["prev2_step"])), 2.0)
                        pred = pred + (taylor_alpha * ratio) * (pred - stats["prev2_delta"])
                    return hidden_states + pred
                stats["skip_active"] = False
                stats["consec"] = 0
                stats["computed"] += 1
                stats["cur_in"] = hidden_states.detach().clone()
                return _o(hidden_states, *a, **kw)
            blk.forward = _b0
        elif i == n_blk - 1:
            def _bl(hidden_states, *a, _o=_orig, **kw):
                if stats["skip_active"]:
                    stats["skip_active"] = False
                    return hidden_states
                out = _o(hidden_states, *a, **kw)
                stats["prev2_delta"] = stats["prev_delta"]
                stats["prev2_step"] = stats["prev_step"]
                stats["prev_in"] = stats["cur_in"]
                stats["prev_delta"] = (out - stats["cur_in"]).detach()
                stats["prev_step"] = int(state.current_step)
                return out
            blk.forward = _bl
        else:
            def _bm(hidden_states, *a, _o=_orig, **kw):
                return hidden_states if stats["skip_active"] else _o(hidden_states, *a, **kw)
            blk.forward = _bm
    return stats


STEP_CACHE_PRESETS: Dict[str, Dict[str, Any]] = {
    "P10_iso50_triton": {"step_cache_mode": "none"},
    "P10_strict_ssim85": {"step_cache_mode": "adaptive", "tc_min_step": 6, "tc_max_step": 42, "tc_max_consec": 2, "tc_thresh": 0.22, "taylor_alpha": 0.35},
    "P10_balanced_taylorseer": {"step_cache_mode": "adaptive", "tc_min_step": 5, "tc_max_step": 44, "tc_max_consec": 3, "tc_thresh": 0.35, "taylor_alpha": 0.20},
    "P10_turbo_teacache": {"step_cache_mode": "adaptive", "tc_min_step": 4, "tc_max_step": 45, "tc_max_consec": 4, "tc_thresh": 0.45, "taylor_alpha": 0.0},
}
