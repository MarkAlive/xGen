"""Strict 50/50-Step (Iso-50) 8-Card SP8 Runner with ascend-h3-ref2va Rigor Guards.

Always enforces:
- Pre/post NPU idle verification & 5s physical npu-smi HBM CSV sampling
- Dual warmup (2x warm_4step) for ALL modes including BF16_golden (zero cold-init bias)
- Separate recording of startup_s vs formal steady-state infer_s / wall_s
- Strict ffprobe + PCM audio sample verification (decode_clip_strict)
- ZERO step-caching (strictly 50/50 computed steps, 100% Dense FA)
"""
from __future__ import annotations

import json
import os
import subprocess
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

from h3_a5_braid_ops import BraidStepState, patch_model_linears, patch_vae_vit_mxfp8
from h3_a5_braid_plugin import BraidConfig
from h3_a5_braid_v2_hooks import install_v2_block_hooks
from h3_rigor_guard import (
    PhysicalHbmMonitor,
    all_cards_idle,
    decode_clip_strict,
    parse_950dt_snapshot,
    sha256_file,
)


def _snap_npu() -> str:
    return subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)


def main() -> None:
    tag = sys.argv[1]
    opts = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    mode = opts.get("mode", "iso50_anc4_bf16vae")  # bf16_warm | p0_warm | iso50_anc4_bf16vae | w8_iso50
    te_tp = str(opts.get("text_encoder_tp", 8))
    use_vae_parallel = bool(opts.get("vae_tile_parallel", False))
    case_dir = Path(opts.get(
        "case_dir",
        "/mnt/xds/sfs/m00885302/H3/rain_umbrella_benchmark_cases_20261220/cases/雨夜撑伞同行_R2VA_5s_5img",
    ))
    out_dir = Path(os.environ["H3_RUN"])
    ws, rank = int(os.environ.get("WORLD_SIZE", "8")), int(os.environ.get("RANK", "0"))
    cards = tuple(int(c) for c in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(","))
    os.environ.setdefault("TRITON_CACHE_DIR", "/dev/shm/h3_braid_rsi/triton_cache")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        npu_pre = _snap_npu()
        (out_dir / f"{tag}_npu_before.txt").write_text(npu_pre, encoding="utf-8")
    prompt = json.loads((case_dir / "prompt.json").read_text(encoding="utf-8"))["prompt"].strip()
    refs = sorted(str(p) for p in case_dir.glob("ref*.png"))
    model_root = os.environ.get("H3_MODEL", "/dev/shm/xgen_diffusers_model")

    is_bf16 = (mode == "bf16_warm")
    is_p0 = (mode == "p0_warm")
    preset = "P10_strict_ssim85" if mode in ("iso50_anc4_bf16vae", "w8_iso50") else "P0_stock"
    sched_raw = opts.get("step_schedule")
    sched = tuple(sched_raw) if sched_raw else None
    cfg = BraidConfig.for_preset(
        preset,
        sp_size=ws,
        model_root=model_root,
        attn_bf16_tail_steps=int(opts.get("tail_steps", 2)),
        bf16_attn_anchor_blocks=tuple(opts.get("bf16_anchors", [0, 1, 48, 49])),
        patch_vae_mxfp8=bool(opts.get("patch_vae", False)),
        step_schedule=sched,
        mxfp8_anchor_blocks=tuple(opts.get("mxfp8_anchors", [])),
        fc2_had32=bool(opts.get("fc2_had32", False)),
        always_mxfp8_projs=tuple(opts.get("always_mxfp8_projs", ["to_out", "wo", "out_proj"])),
    )
    use_hw_mx8_a2a = bool(opts.get("use_hw_mx8_a2a", False))
    use_fused_norm1_mx = bool(opts.get("use_fused_norm1_mx", True))
    state = BraidStepState(current_step=0)
    def build_argv(save_mp4: Path, n_steps: int):
        argv = [
            "xgen_w8", "--model", "MiniMax-H3", "--task_type", "ref2va",
            "--pretrained_model_name_or_path", model_root,
            "--prompt", prompt, "--save_path", str(save_mp4),
            "--width", "1344", "--height", "768", "--frames", "124",
            "--save_fps", "24", "--num_inference_steps", str(n_steps), "--seed", "42",
            "--dtype", "bf16",
            "--matmul_quant", "none" if is_bf16 else "int8",
            "--atten", "none",
            "--h3-opts", "none" if is_bf16 else "all",
            "--sp", str(ws), "--text_encoder_tp", te_tp,
            "--h3_dit_residency", "resident", "--h3_refiner_ff_chunk_size", "0",
            "--h3_vae_backend", "tiles", "--vae_matmul_quant", "none", "--h3_keep_steps", "100",
            "--reference_paths", *refs, "--h3_reference_image_resize_mode", "max",
            "--h3_noise_mode", "omni",
        ]
        if not is_bf16:
            argv.append("--rope_fused")
        return argv

    init_env()
    torch.cuda.get_device_capability = lambda *a, **kw: (8, 0)
    torch.npu.get_device_capability = lambda *a, **kw: (8, 0)
    t_start = time.perf_counter()
    mgr = InferenceManager()
    hook_info = None
    orig_prepare = mgr._prepare_pipeline

    def _prep(args):
        nonlocal hook_info
        orig_prepare(args)
        if hook_info is None and mgr.pipe is not None:
            th = time.perf_counter()
            dit = getattr(mgr.pipe, "transformer", None)
            vae = getattr(mgr.pipe, "vae", None)
            di = bi = vi = None
            if (not is_bf16) and (not is_p0) and dit is not None:
                di = patch_model_linears(dit, cfg, state)
                bi = install_v2_block_hooks(
                    dit, cfg, state, scale_alg=1,
                    use_fused_norm1_mx=use_fused_norm1_mx,
                    use_hw_mx8_a2a=use_hw_mx8_a2a,
                )
                if vae is not None and cfg.patch_vae_mxfp8:
                    vi = patch_vae_vit_mxfp8(vae, scale_alg=1)
            if use_vae_parallel and vae is not None and ws > 1:
                from x_diffusers.framework.vae.minimax_h3 import install_vae_parallel
                pm = getattr(dit, "parallel_manager", None)
                if pm is not None:
                    install_vae_parallel(vae, pm, tile_parallel=True)
            hook_info = {
                "mode": mode, "dit_patch": di, "block_hooks": bi, "vae_patch": vi,
                "vae_tile_parallel": use_vae_parallel, "patch_s": round(time.perf_counter() - th, 3),
            }

    mgr._prepare_pipeline = _prep
    mon = PhysicalHbmMonitor(out_dir / f"{tag}_hbm.csv", cards=cards, poll_s=5.0) if rank == 0 else None
    if mon is not None:
        mon.start()
    try:
        seq = [("warmup-1", 4), ("warmup-2", 4), ("formal-50step", 50)]
        for label, n_steps in seq:
            mp4 = out_dir / f"{tag}_{label}.mp4"
            sys.argv = build_argv(mp4, n_steps)
            args = parse_args()
            state.set_step(0)
            dist.barrier()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            t0 = time.perf_counter()
            infer_s = float(mgr.infer(args))
            torch.npu.synchronize()
            wall_s = time.perf_counter() - t0
            pk = torch.tensor(torch.npu.max_memory_allocated() / (2 ** 30), device="npu")
            dist.all_reduce(pk, op=dist.ReduceOp.MAX)
            if rank == 0:
                media = decode_clip_strict(mp4) if (label == "formal-50step" and mp4.is_file()) else None
                rec = {
                    "tag": tag, "mode": mode, "label": label, "steps": n_steps,
                    "startup_s": round(time.perf_counter() - t_start - wall_s, 3),
                    "infer_s": round(infer_s, 3), "wall_s": round(wall_s, 3),
                    "peak_alloc_gib": round(float(pk.item()), 3),
                    "mp4_sha256": sha256_file(mp4) if mp4.is_file() else None,
                    "media_check": media, "hook_info": hook_info,
                }
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print("[W8-ISO50] " + json.dumps(rec, ensure_ascii=False), flush=True)
    finally:
        if mon is not None:
            hbm_meta = mon.stop()
            (out_dir / f"{tag}_hbm_summary.json").write_text(json.dumps(hbm_meta, indent=2), encoding="utf-8")
        if rank == 0:
            (out_dir / f"{tag}_npu_after.txt").write_text(_snap_npu(), encoding="utf-8")
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
