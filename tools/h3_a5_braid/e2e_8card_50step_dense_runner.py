"""Adaptive 8/4/2-Card 50-Step 100%-Dense-FA Offline xGen E2E Runner (H3-Braid-RSI v1).

Generates synchronized video+audio MP4s on `雨夜撑伞同行_R2VA_5s_5img` (1344x768, 124 frames,
24 fps, seed=42, 50 Euler steps) for P0_stock or P10 presets without Sparse FA or vllm-omni.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
sys.modules.setdefault("ffmpeg", types.ModuleType("ffmpeg"))
from x_diffusers import InferenceManager, init_env, parse_args
import x_diffusers.framework.h3_encoders as _h3_enc
_h3_enc.configure_vision = lambda *a, **kw: None

from h3_a5_braid_ops import BraidStepState, install_live_xgen_hooks
from h3_a5_braid_plugin import BraidConfig, H3A5BraidPlugin


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    preset = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("H3_BRAID_PRESET", "P0_stock")
    do_warmup = (sys.argv[2] == "1") if len(sys.argv) > 2 else (os.environ.get("H3_DO_WARMUP", "1") == "1")
    world_size = int(os.environ.get("WORLD_SIZE", "8"))
    rank = int(os.environ.get("RANK", "0"))
    if 56 % world_size != 0 or 64 % world_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must divide 56 DiT heads and 64 Text heads (use 8, 4, 2, or 1)")

    case_dir = Path(os.environ.get(
        "H3_CASE_DIR",
        "/mnt/xds/sfs/m00885302/H3/rain_umbrella_benchmark_cases_20261220/cases/雨夜撑伞同行_R2VA_5s_5img",
    ))
    out_dir = Path(os.environ["H3_RUN"])
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    prompt_meta = json.loads((case_dir / "prompt.json").read_text(encoding="utf-8"))
    prompt = prompt_meta["prompt"].strip()
    refs = [str(case_dir / f"ref{i:02d}.png") for i in range(1, 6)]

    model_root = os.environ.get("H3_MODEL", "/dev/shm/xgen_diffusers_model")
    dit_path = os.environ.get("H3_DIT", f"{model_root}/transformer_ref")
    adaln_path = os.environ.get("H3_ADALN", "/dev/shm/h3_braid_rsi/ref2va-51step.safetensors")

    cfg = BraidConfig.for_preset(preset, sp_size=world_size, model_root=model_root, adaln_cache_path=adaln_path)
    plugin = H3A5BraidPlugin(cfg)
    state = BraidStepState(current_step=0)
    phaa_splits = "2" if world_size in (8, 4) else "1"

    def build_argv(save_mp4: Path, n_steps: int = 50):
        argv = [
            "xgen_dense_e2e", "--model", "MiniMax-H3", "--task_type", "ref2va",
            "--pretrained_model_name_or_path", model_root,
            "--prompt", prompt, "--save_path", str(save_mp4),
            "--width", "1344", "--height", "768", "--frames", "124",
            "--save_fps", "24", "--num_inference_steps", str(n_steps), "--seed", "42",
            "--dtype", "bf16", "--matmul_quant", "int8", "--atten", "none", "--h3-opts", "all",
            "--rope_fused", "--sp", str(world_size), "--text_encoder_tp", "1",
            "--h3_dit_residency", "resident",
            "--h3_refiner_ff_chunk_size", "0", "--h3_vae_backend", "tiles",
            "--vae_matmul_quant", "none", "--h3_keep_steps", "100",
            "--reference_paths", *refs, "--h3_reference_image_resize_mode", "max",
            "--h3_noise_mode", "omni",
        ]
        return argv

    init_env()
    torch.cuda.get_device_capability = lambda *a, **kw: (8, 0)
    torch.npu.get_device_capability = lambda *a, **kw: (8, 0)
    manager = InferenceManager()
    hook_info = None
    orig_prepare = manager._prepare_pipeline
    def _prepare_and_hook(args):
        nonlocal hook_info
        orig_prepare(args)
        if hook_info is None and manager.pipe is not None:
            t_h0 = time.perf_counter()
            hook_info = install_live_xgen_hooks(manager.pipe, cfg, state)
            hook_info["patch_seconds"] = round(time.perf_counter() - t_h0, 3)
            if rank == 0:
                print(f"[BRAID-HOOK-INSTALLED] preset={preset} info={json.dumps(hook_info, ensure_ascii=False)}", flush=True)
    manager._prepare_pipeline = _prepare_and_hook

    runs_to_do = [("warm_rain_4step", True, 4), ("rain_5s_5img_50step", False, 50)] if do_warmup else [("rain_5s_5img_50step", False, 50)]
    for tag, is_warm, n_steps in runs_to_do:
        sys.argv = build_argv(out_dir / f"{tag}.mp4", n_steps)
        args = parse_args()
        state.set_step(0)
        if hook_info is not None:
            hook_info["attn_calls"] = 0
            if isinstance(hook_info.get("megakernel"), dict):
                hook_info["megakernel"]["ffn_swiglu_mx_calls"] = 0
                hook_info["megakernel"]["block_adaln_ffn_calls"] = 0
        dist.barrier()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        t0 = time.perf_counter()
        infer_cost = manager.infer(args)
        torch.npu.synchronize()
        wall_s = time.perf_counter() - t0
        peak_gib = torch.tensor(torch.npu.max_memory_allocated() / (2 ** 30), device="npu")
        dist.all_reduce(peak_gib, op=dist.ReduceOp.MAX)
        if rank == 0:
            mp4 = out_dir / f"{tag}.mp4"
            rec = {
                "preset": preset, "identity": plugin.identity, "world_size": world_size,
                "tag": tag, "warmup": is_warm, "eval_steps": n_steps, "infer_seconds": round(float(infer_cost), 3),
                "wall_seconds": round(float(wall_s), 3), "peak_allocated_gib": round(float(peak_gib.item()), 3),
                "mp4": str(mp4), "mp4_bytes": mp4.stat().st_size if mp4.is_file() else 0,
                "mp4_sha256": sha256_file(mp4) if mp4.is_file() else None,
                "hook_info": hook_info,
            }
            with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print("[BRAID-E2E-RESULT] " + json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
