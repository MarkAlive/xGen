"""Zero-Intrusion Offline xGen Plugin for MiniMax-H3 on Ascend 950DT (H3-Braid-RSI v1).

Provides EvoInfer/RSInfer-style toggleable optimization hooks with canonical
SHA-256 config identity, 50-step AdaLN cache verification, and shape/accuracy guards.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


SUPPORTED_SHAPES: Dict[str, Tuple[int, int]] = {
    "S1_T2VA_5s": (4808, 38464),
    "S2_R2VA_5s_5img": (6144, 49152),
    "S3_R2VA_15s_5img": (15104, 120832),
}


@dataclass(frozen=True)
class BraidConfig:
    target_case: str = "雨夜撑伞同行_R2VA_5s_5img"
    eval_steps: int = 50
    num_blocks: int = 50
    video_shift: float = 12.0
    audio_shift: float = 3.0
    sp_size: int = 8
    hidden_size: int = 5376
    num_heads: int = 56
    head_dim: int = 128
    ffn_hidden: int = 14336
    enable_megakernel: bool = True
    matmul_mode: str = "w8a8"      # "w8a8" | "mxfp8" | "mxfp4"
    attn_mode: str = "bf16"        # "bf16" | "fp8_e4m3" | "hifp8" | "mxfp8"
    quant_a2a: bool = False        # CR-02: 8-bit SP8 All-to-All transport
    step_schedule: Optional[Tuple[int, str, str]] = None  # e.g. (35, "mxfp4", "mxfp8")
    mxfp8_anchor_blocks: Tuple[int, ...] = ()  # Outlier blocks kept in MXFP8 (e.g. (24, 49))
    always_mxfp8_projs: Tuple[str, ...] = ("to_out", "wo", "out_proj")  # Knapsack-25%: keep wo in MXFP8
    fc2_had32: bool = True  # Cube @ H32 on fc2/ff.net.2 (+0.53 dB -> 41.04 dB)
    bf16_attn_anchor_blocks: Tuple[int, ...] = (49,)  # attn-2: block 49 K kurtosis=14.08 -> BF16
    attn_bf16_tail_steps: int = 5  # attn-1: final 5 steps (57.14% dt) in BF16 (+7.36 dB -> 48.12 dB)
    prequant_ref_kv_slab: bool = True  # mega-2: bit-exact C8V16 k_ref/v_ref slab (saves 0.817s S2)
    stem_h128_blocks: Tuple[int, ...] = ()  # P8: post-RoPE H128 blocks (0..10, 12)
    keep_int8_tail_blocks: Tuple[int, ...] = ()  # P9: blocks kept in W8A8 INT8 (40..49)
    force_int8_projs: Tuple[str, ...] = ()       # Optional projection substrings forced to W8A8 INT8
    mxfp8_scale_alg: int = 1       # MXFP8 dynamic quant scale_alg (1=default round-up/RNE, 0=legacy)
    teacache_skip_early: int = 0  # 0=off, 16=fixed_skip16_reuse [2..30]
    vae_tile_batch_size: int = 32  # attn-2 W7: -0.135s on 36L Video VAE ViT
    patch_vae_mxfp8: bool = True   # False keeps VAE encoder/decoder 100% exact FP16/BF16
    adaln_cache_path: str = "/dev/shm/h3_braid_rsi/ref2va-51step.safetensors"
    model_root: str = "/dev/shm/xgen_diffusers_model"
    min_psnr_db: float = 40.0
    min_cos: float = 0.999
    max_rel_l2: float = 0.02
    extra_env: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if self.matmul_mode not in ("w8a8", "mxfp8", "mxfp4"):
            raise ValueError(f"Unsupported matmul_mode: {self.matmul_mode}")
        if self.attn_mode not in ("bf16", "fp8_e4m3", "hifp8", "mxfp8"):
            raise ValueError(f"Unsupported attn_mode: {self.attn_mode}")
        if self.eval_steps not in (20, 50):
            raise ValueError(f"eval_steps must be 20 or 50, got {self.eval_steps}")
        if self.quant_a2a and self.attn_mode == "bf16":
            raise ValueError("quant_a2a=True requires an 8-bit attn_mode")
        if self.step_schedule is not None:
            k, m_early, m_late = self.step_schedule
            if not (0 < k < self.eval_steps):
                raise ValueError(f"step_schedule switch step must be in (0, {self.eval_steps}), got {k}")
            for m in (m_early, m_late):
                if m not in ("w8a8", "mxfp8", "mxfp4"):
                    raise ValueError(f"Unsupported step_schedule mode: {m}")

    def active_matmul_mode(self, step_idx: int, block_idx: Optional[int] = None, proj_name: str = "") -> str:
        if proj_name and any(tok in proj_name for tok in self.always_mxfp8_projs):
            return "mxfp8"
        if block_idx is not None and block_idx in self.mxfp8_anchor_blocks:
            return "mxfp8"
        if self.step_schedule is None:
            return self.matmul_mode
        k, m_early, m_late = self.step_schedule
        return m_early if step_idx < k else m_late

    def step_schedule_summary(self) -> str:
        if self.step_schedule is None:
            return f"{self.eval_steps}x{self.matmul_mode}"
        k, m_early, m_late = self.step_schedule
        return f"{k}x{m_early}+{self.eval_steps - k}x{m_late}"

    @classmethod
    def for_preset(cls, name: str, **overrides: Any) -> "BraidConfig":
        presets: Dict[str, Dict[str, Any]] = {
            "P0_stock": dict(enable_megakernel=False, matmul_mode="w8a8", attn_mode="bf16", quant_a2a=False, step_schedule=None),
            "P4_braid_mxfp8_sage": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=None),
            "P5_step_hybrid_35mxfp4_15mxfp8": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=(35, "mxfp4", "mxfp8"), mxfp8_anchor_blocks=(24, 49), fc2_had32=True),
            "P6_mxfp8_fc2had_sage": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=None, fc2_had32=True),
            "P6_step35_15_knap25": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=(35, "mxfp4", "mxfp8"), mxfp8_anchor_blocks=(), always_mxfp8_projs=("to_out", "wo", "out_proj"), fc2_had32=True),
            "P7_mxfp8_alg1_kvslab": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=None, fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5),
            "P7_step35_15_knap25_triton": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=(35, "mxfp4", "mxfp8"), mxfp8_anchor_blocks=(), always_mxfp8_projs=("to_out", "wo", "out_proj"), fc2_had32=True, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5),
            "P8_mxfp8_alg1_stemH128": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=None, fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12)),
            "P8_step35_15_knap50b_cal": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=(35, "mxfp4", "mxfp8"), mxfp8_anchor_blocks=(), always_mxfp8_projs=("to_out", "wo", "out_proj", "fc1", "w_fc1", "linear_1"), fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12)),
            "P9_mxfp8_35_int8_15": dict(enable_megakernel=True, matmul_mode="w8a8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=(35, "mxfp8", "w8a8"), mxfp8_anchor_blocks=(), always_mxfp8_projs=(), fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), keep_int8_tail_blocks=tuple(range(40, 50))),
            "P9_knap50b_35_int8_15": dict(enable_megakernel=True, matmul_mode="w8a8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=(35, "mxfp4", "w8a8"), mxfp8_anchor_blocks=(), always_mxfp8_projs=("to_out", "wo", "out_proj", "fc1", "w_fc1", "linear_1"), fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), keep_int8_tail_blocks=tuple(range(40, 50))),
            "P10_mxfp8_alg1_triton2d": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=None, mxfp8_anchor_blocks=(), always_mxfp8_projs=(), fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), keep_int8_tail_blocks=(), vae_tile_batch_size=32),
            "P10_knap50b_35_mxfp8_15_triton2d": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=(35, "mxfp4", "mxfp8"), mxfp8_anchor_blocks=(), always_mxfp8_projs=("to_out", "wo", "out_proj", "fc1", "w_fc1", "linear_1", "ff.net.0"), fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=5, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), keep_int8_tail_blocks=(), vae_tile_batch_size=32),
            "P11_mxfp8_vae_exact_tail10": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=None, fc2_had32=False, bf16_attn_anchor_blocks=(0, 1, 48, 49), attn_bf16_tail_steps=10, stem_h128_blocks=(), patch_vae_mxfp8=False),
            "P11_w8a8_sharedqkv_c8v16_tail10": dict(enable_megakernel=False, matmul_mode="w8a8", attn_mode="fp8_e4m3", quant_a2a=True, step_schedule=None, fc2_had32=False, bf16_attn_anchor_blocks=(0, 1, 48, 49), attn_bf16_tail_steps=10, stem_h128_blocks=(), patch_vae_mxfp8=False),
            # H3-Braid-RSI v2 Verified SP8 50-Step Production Presets (use with --text_encoder_tp 8 H3_VAE_ENC_BATCH=1)
            "P10_iso50_triton": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=False, step_schedule=None, fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(49,), attn_bf16_tail_steps=2, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), patch_vae_mxfp8=True),
            "P10_strict_ssim85": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=False, step_schedule=None, fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(0, 1, 48, 49), attn_bf16_tail_steps=5, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), patch_vae_mxfp8=False),
            "P10_balanced_taylorseer": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=False, step_schedule=None, fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(0, 1, 48, 49), attn_bf16_tail_steps=2, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), patch_vae_mxfp8=False),
            "P10_turbo_teacache": dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="fp8_e4m3", quant_a2a=False, step_schedule=None, fc2_had32=False, prequant_ref_kv_slab=True, bf16_attn_anchor_blocks=(0, 1, 48, 49), attn_bf16_tail_steps=2, stem_h128_blocks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12), patch_vae_mxfp8=False),
        }
        if name not in presets:
            raise ValueError(f"Unknown preset: {name} (expected {list(presets)})")
        kw = dict(presets[name])
        kw.update(overrides)
        return cls(**kw)

    def canonical_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def config_sha256(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_shape_guard(m_local: int, s_global: int, sp_size: int = 8) -> bool:
    """Reject degenerate or non-SP-aligned sequence lengths before dispatch."""
    if m_local <= 0 or s_global <= 0 or sp_size <= 0:
        return False
    return (s_global == m_local * sp_size) and (m_local % 16 == 0 or (m_local, s_global) in SUPPORTED_SHAPES.values())


def check_accuracy_guard(metrics: Dict[str, float], cfg: BraidConfig) -> Tuple[bool, List[str]]:
    """Verify paired stock-vs-candidate metrics against configured thresholds."""
    reasons: List[str] = []
    if metrics.get("cos", 0.0) < cfg.min_cos:
        reasons.append(f"cos={metrics.get('cos')} < {cfg.min_cos}")
    if metrics.get("psnr_db", 0.0) < cfg.min_psnr_db:
        reasons.append(f"psnr_db={metrics.get('psnr_db')} < {cfg.min_psnr_db}")
    if metrics.get("rel_l2", 1.0) > cfg.max_rel_l2:
        reasons.append(f"rel_l2={metrics.get('rel_l2')} > {cfg.max_rel_l2}")
    return (len(reasons) == 0), reasons


class H3A5BraidPlugin:
    """Zero-intrusion runtime patch manager for Offline Standalone xGen."""

    def __init__(self, cfg: Optional[BraidConfig] = None) -> None:
        self.cfg = cfg or BraidConfig()
        self.cfg.validate()
        self._installed: bool = False
        self._restore_hooks: List[Tuple[Any, str, Any]] = []
        self._registered_ops: Dict[str, Callable[..., Any]] = {}

    @property
    def identity(self) -> str:
        return self.cfg.config_sha256()[:16]

    def register_op(self, name: str, fn: Callable[..., Any]) -> None:
        self._registered_ops[name] = fn

    def install(self, targets: Optional[Dict[str, Tuple[Any, str]]] = None) -> Dict[str, Any]:
        """Swap targeted module attributes cleanly while retaining originals."""
        if self._installed:
            return {"status": "already_installed", "identity": self.identity}
        swapped: List[str] = []
        for name, (owner, attr) in (targets or {}).items():
            if name in self._registered_ops and hasattr(owner, attr):
                self._restore_hooks.append((owner, attr, getattr(owner, attr)))
                setattr(owner, attr, self._registered_ops[name])
                swapped.append(f"{type(owner).__name__}.{attr}")
        self._installed = True
        return {"status": "installed", "identity": self.identity, "swapped": swapped}

    def uninstall(self) -> Dict[str, Any]:
        restored = len(self._restore_hooks)
        while self._restore_hooks:
            owner, attr, orig = self._restore_hooks.pop()
            setattr(owner, attr, orig)
        self._installed = False
        return {"status": "uninstalled", "restored": restored}

    def verify_adaln_cache(self, path: Optional[str] = None) -> Dict[str, Any]:
        cache = Path(path or self.cfg.adaln_cache_path)
        meta_path = Path(str(cache) + ".json")
        if not cache.is_file():
            return {"ok": False, "error": f"missing cache: {cache}"}
        meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if not meta:
            from safetensors import safe_open
            with safe_open(str(cache), framework="pt", device="cpu") as f:
                meta = dict(f.metadata() or {})
        checks = {
            "num_eval_steps": str(self.cfg.eval_steps),
            "video_shift": str(self.cfg.video_shift),
            "audio_shift": str(self.cfg.audio_shift),
            "model_variant": "Ref2VA",
            "num_blocks": str(self.cfg.num_blocks),
        }
        mismatches = {k: (meta.get(k), v) for k, v in checks.items() if str(meta.get(k)) != v}
        return {"ok": not mismatches, "bytes": cache.stat().st_size, "metadata": meta, "mismatches": mismatches}

    def build_env(self) -> Dict[str, str]:
        env = {
            "H3_BRAID_CONFIG_SHA256": self.cfg.config_sha256(),
            "H3_BRAID_ENABLE_MEGAKERNEL": "1" if self.cfg.enable_megakernel else "0",
            "H3_BRAID_MATMUL_MODE": self.cfg.matmul_mode,
            "H3_BRAID_ATTN_MODE": self.cfg.attn_mode,
            "H3_BRAID_QUANT_A2A": "1" if self.cfg.quant_a2a else "0",
            "H3_BRAID_STEP_SCHEDULE": self.cfg.step_schedule_summary(),
            "H3_BRAID_MXFP8_ANCHOR_BLOCKS": ",".join(str(b) for b in self.cfg.mxfp8_anchor_blocks),
            "H3_BRAID_ALWAYS_MXFP8_PROJS": ",".join(self.cfg.always_mxfp8_projs),
            "H3_BRAID_FC2_HAD32": "1" if self.cfg.fc2_had32 else "0",
            "H3_BRAID_BF16_ATTN_ANCHORS": ",".join(str(b) for b in self.cfg.bf16_attn_anchor_blocks),
            "H3_BRAID_ATTN_BF16_TAIL_STEPS": str(self.cfg.attn_bf16_tail_steps),
            "H3_BRAID_PREQUANT_REF_KV_SLAB": "1" if self.cfg.prequant_ref_kv_slab else "0",
            "H3_BRAID_STEM_H128_BLOCKS": ",".join(str(b) for b in self.cfg.stem_h128_blocks),
            "H3_BRAID_KEEP_INT8_TAIL_BLOCKS": ",".join(str(b) for b in self.cfg.keep_int8_tail_blocks),
            "H3_BRAID_TEACACHE_SKIP_EARLY": str(self.cfg.teacache_skip_early),
            "H3_BRAID_VAE_TILE_BATCH_SIZE": str(self.cfg.vae_tile_batch_size),
            "H3_BRAID_ADALN_CACHE": self.cfg.adaln_cache_path,
        }
        env.update(self.cfg.extra_env)
        return env

    def build_xgen_argv(self, xgen_entry: str, prompt_json: str, output_dir: str) -> List[str]:
        return [
            "torchrun", f"--nproc_per_node={self.cfg.sp_size}", xgen_entry,
            "--model_dir", self.cfg.model_root,
            "--case", self.cfg.target_case,
            "--prompt_json", prompt_json,
            "--num_inference_steps", str(self.cfg.eval_steps),
            "--video_shift", str(self.cfg.video_shift),
            "--audio_shift", str(self.cfg.audio_shift),
            "--adaln_cache", self.cfg.adaln_cache_path,
            "--sp_size", str(self.cfg.sp_size),
            "--output_dir", output_dir,
            "--disable_sparse_fa",
            "--braid_step_schedule", self.cfg.step_schedule_summary(),
            "--braid_config_sha256", self.cfg.config_sha256(),
        ]


def run_smoke_check(cfg: Optional[BraidConfig] = None) -> Dict[str, Any]:
    plugin = H3A5BraidPlugin(cfg)
    cache_info = plugin.verify_adaln_cache()
    shape_ok = {k: check_shape_guard(m, s, plugin.cfg.sp_size) for k, (m, s) in SUPPORTED_SHAPES.items()}
    return {
        "config_sha256": plugin.cfg.config_sha256(),
        "identity": plugin.identity,
        "env": plugin.build_env(),
        "shape_guards": shape_ok,
        "adaln_cache": cache_info,
        "sample_argv": plugin.build_xgen_argv(
            "/mnt/xds/sfs/m00885302/H3/xGen/run_h3_offline.py",
            "/dev/shm/h3_braid_rsi/rain_5s_5img.json",
            "/dev/shm/h3_braid_rsi/out_rain_50step",
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_smoke_check(), indent=2, ensure_ascii=False))
