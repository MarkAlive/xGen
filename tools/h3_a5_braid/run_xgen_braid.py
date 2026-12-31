"""Zero-intrusion Braid-RSI wrapper around xGen tools/h3_sp8/run_xgen.py.

Reads H3_BRAID_* env vars, instantiates BraidConfig + H3A5BraidPlugin, installs
step-indexed quantization / attention / megakernel hooks, delegates to run_xgen.main(),
and restores original callables cleanly in finally.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

PLUGIN_DIR = Path(__file__).resolve().parent
XGEN_SP8_DIR = Path(os.environ.get("XGEN_ROOT", "/mnt/xds/sfs/m00885302/H3/xGen")) / "tools" / "h3_sp8"
for p in (str(PLUGIN_DIR), str(XGEN_SP8_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from h3_a5_braid_plugin import BraidConfig, H3A5BraidPlugin  # noqa: E402


def _parse_schedule(spec: str) -> Optional[Tuple[int, str, str]]:
    """Parse e.g. '35xmxfp4+15xmxfp8' -> (35, 'mxfp4', 'mxfp8'), or '50xmxfp8' -> None."""
    if not spec or "+" not in spec:
        return None
    early, late = spec.split("+", 1)
    k_str, m_early = early.split("x", 1)
    _, m_late = late.split("x", 1)
    return (int(k_str), m_early.strip(), m_late.strip())


def _parse_anchors(spec: str) -> Tuple[int, ...]:
    if not spec.strip():
        return ()
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def load_braid_config_from_env() -> BraidConfig:
    return BraidConfig(
        eval_steps=int(os.environ.get("H3_BRAID_EVAL_STEPS", "50")),
        enable_megakernel=os.environ.get("H3_BRAID_ENABLE_MEGAKERNEL", "0") == "1",
        matmul_mode=os.environ.get("H3_BRAID_MATMUL_MODE", "w8a8"),
        attn_mode=os.environ.get("H3_BRAID_ATTN_MODE", "bf16"),
        quant_a2a=os.environ.get("H3_BRAID_QUANT_A2A", "0") == "1",
        step_schedule=_parse_schedule(os.environ.get("H3_BRAID_STEP_SCHEDULE", "")),
        mxfp8_anchor_blocks=_parse_anchors(os.environ.get("H3_BRAID_MXFP8_ANCHOR_BLOCKS", "")),
        always_mxfp8_projs=tuple(x.strip() for x in os.environ.get("H3_BRAID_ALWAYS_MXFP8_PROJS", "to_out,wo,out_proj").split(",") if x.strip()),
        fc2_had32=os.environ.get("H3_BRAID_FC2_HAD32", "1") == "1",
        stem_h128_blocks=_parse_anchors(os.environ.get("H3_BRAID_STEM_H128_BLOCKS", "")),
        keep_int8_tail_blocks=_parse_anchors(os.environ.get("H3_BRAID_KEEP_INT8_TAIL_BLOCKS", "")),
        teacache_skip_early=int(os.environ.get("H3_BRAID_TEACACHE_SKIP_EARLY", "0")),
        vae_tile_batch_size=int(os.environ.get("H3_BRAID_VAE_TILE_BATCH_SIZE", "32")),
        adaln_cache_path=os.environ.get("H3_BRAID_ADALN_CACHE", "/dev/shm/h3_braid_rsi/ref2va-51step.safetensors"),
        model_root=os.environ.get("H3_MODEL", "/dev/shm/xgen_diffusers_model"),
    )


def main() -> None:
    cfg = load_braid_config_from_env()
    plugin = H3A5BraidPlugin(cfg)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        print(
            "[BRAID-WRAPPER] "
            + json.dumps(
                {
                    "identity": plugin.identity,
                    "schedule": cfg.step_schedule_summary(),
                    "anchor_blocks": list(cfg.mxfp8_anchor_blocks),
                    "attn_mode": cfg.attn_mode,
                    "quant_a2a": cfg.quant_a2a,
                    "megakernel": cfg.enable_megakernel,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    # Optional hook registration module for compiled Braid kernels (if present)
    targets = {}
    if cfg.enable_megakernel or cfg.matmul_mode != "w8a8" or cfg.attn_mode != "bf16":
        try:
            import h3_a5_braid_ops  # type: ignore

            targets = h3_a5_braid_ops.register_all(plugin, cfg) or {}
        except ImportError:
            if rank == 0:
                print("[BRAID-WRAPPER] h3_a5_braid_ops not found; running baseline path with env flags.", flush=True)

    plugin.install(targets)
    try:
        import run_xgen  # noqa: E402

        run_xgen.main()
    finally:
        plugin.uninstall()


if __name__ == "__main__":
    main()
