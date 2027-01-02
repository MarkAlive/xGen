"""Batch B: Persistent 8-Card SP8 Multi-Scene 24-Case Runner (strict 50/50 Iso-50).

Runs BF16 or v8 config across all 24 official cases from multiscene_24cases.json
with a single pipeline load (persistent process) and saves metrics.jsonl + MP4s.
"""
from __future__ import annotations
import json, os, sys, time, types
from pathlib import Path
import torch, torch.distributed as dist, torch_npu  # noqa: F401
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
sys.modules.setdefault("ffmpeg", types.ModuleType("ffmpeg"))
from x_diffusers import InferenceManager, init_env, parse_args
import x_diffusers.framework.h3_encoders as _h3_enc
_h3_enc.configure_vision = lambda *a, **kw: None
from h3_a5_braid_ops import BraidStepState, patch_model_linears, patch_vae_vit_mxfp8
from h3_a5_braid_plugin import BraidConfig
from h3_a5_braid_v8_hooks import install_v8_block_hooks
from w10_argv_helper import build_h3_argv, run_timed_infer, snap_npu

_TASK_MAP = {"r2va_5img": "ref2va", "r2va_1img": "ref2va", "i2va": "i2va", "t2va": "t2va"}

def main() -> None:
    tag = sys.argv[1]
    opts = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    mode = opts.get("mode", "v8_iso50")  # bf16_warm | v8_iso50
    manifest_p = Path(opts.get("manifest", os.environ.get("H3_MULTISCENE_MANIFEST", "")))
    inputs_root = Path(opts.get("inputs_root", os.environ.get("H3_INPUTS_ROOT", "")))
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Pass manifest in opts or H3_MULTISCENE_MANIFEST: {manifest_p}")
    cases = json.loads(manifest_p.read_text(encoding="utf-8"))["cases"]
    subset = opts.get("case_ids")
    if subset:
        cases = [c for c in cases if c["cell_id"] in subset]
    out_dir = Path(os.environ["H3_RUN"])
    ws, rank = int(os.environ.get("WORLD_SIZE", "8")), int(os.environ.get("RANK", "0"))
    te_tp = str(opts.get("text_encoder_tp", 8))
    model_root = os.environ.get("H3_MODEL", "/dev/shm/xgen_diffusers_model")
    is_bf16 = (mode == "bf16_warm")
    sched = tuple(opts["step_schedule"]) if opts.get("step_schedule") else None
    scale_alg = int(opts.get("scale_alg", 1))
    int8_tail = tuple(opts.get("keep_int8_tail_blocks", []))
    cfg = BraidConfig.for_preset(
        "P0_stock" if is_bf16 else "P10_strict_ssim85",
        sp_size=ws, model_root=model_root,
        attn_bf16_tail_steps=int(opts.get("tail_steps", 6)),
        bf16_attn_anchor_blocks=tuple(opts.get("bf16_anchors", [0, 1, 48, 49])),
        patch_vae_mxfp8=bool(opts.get("patch_vae", False)),
        step_schedule=sched, fc2_had32=bool(opts.get("fc2_had32", False)),
        keep_int8_tail_blocks=int8_tail, force_int8_projs=tuple(opts.get("force_int8_projs", [])),
        mxfp8_scale_alg=scale_alg,
        always_mxfp8_projs=tuple(opts.get("always_mxfp8_projs", ["to_out", "wo", "out_proj", "fc1", "w_fc1", "linear_1", "ff.net.0"])),
    )
    state = BraidStepState(current_step=0)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{tag}_npu_before.txt").write_text(snap_npu(), encoding="utf-8")
    init_env()
    torch.cuda.get_device_capability = lambda *a, **kw: (8, 0)
    torch.npu.get_device_capability = lambda *a, **kw: (8, 0)
    t_start, mgr, hook_info = time.perf_counter(), InferenceManager(), None
    orig_prepare = mgr._prepare_pipeline
    def _prep(args):
        nonlocal hook_info
        orig_prepare(args)
        if hook_info is None and mgr.pipe is not None:
            dit, vae = getattr(mgr.pipe, "transformer", None), getattr(mgr.pipe, "vae", None)
            use_vae_par = bool(opts.get("vae_tile_parallel", not is_bf16))
            if use_vae_par and vae is not None and ws > 1:
                from x_diffusers.framework.vae.minimax_h3 import install_vae_parallel
                pm = getattr(dit, "parallel_manager", None)
                if pm is not None:
                    install_vae_parallel(vae, pm, tile_parallel=True)
            if (not is_bf16) and dit is not None:
                di = patch_model_linears(dit, cfg, state)
                bi = install_v8_block_hooks(dit, cfg, state, scale_alg, opts.get("adaln_mode", "triton_ub_v2"),
                                            opts.get("attn_backend", "c8v16_m1bf16"), bool(opts.get("use_fused_gate_norm2", False)))
                vi = patch_vae_vit_mxfp8(vae, scale_alg) if (vae is not None and cfg.patch_vae_mxfp8) else None
                hook_info = {"mode": mode, "vae_tile_parallel": use_vae_par, "dit": di, "hooks": bi, "vae": vi}
            else:
                hook_info = {"mode": mode, "vae_tile_parallel": use_vae_par}
    mgr._prepare_pipeline = _prep
    try:
        for i, c in enumerate(cases):
            cid = c["cell_id"]
            prompt = (inputs_root / c["prompt_file"]).read_text(encoding="utf-8").strip()
            refs = [str(inputs_root / p) for p in c["images"]]
            w, h = 1344, 768
            tt = _TASK_MAP.get(c["task"], "ref2va")
            if i == 0:
                wm = out_dir / f"{tag}_warmup.mp4"
                wa = build_h3_argv(model_root, prompt, refs, wm, 4, ws, te_tp, is_bf16, tt, w, h, int(c["frames"]))
                run_timed_infer(mgr, parse_args, state, wa, wm, rank, out_dir, tag, mode, "warmup-1", 4, t_start, hook_info, {"cell_id": cid},
                                expected_w=w, expected_h=h, expected_frames=int(c["frames"]))
            mp4 = out_dir / f"{tag}__{cid}.mp4"
            if opts.get("skip_existing") and mp4.is_file() and mp4.stat().st_size > 1_000_000:
                if rank == 0:
                    print(f"[W10-SKIP] {tag}__{cid}.mp4 ({mp4.stat().st_size} B)", flush=True)
                continue
            av = build_h3_argv(model_root, prompt, refs, mp4, 50, ws, te_tp, is_bf16, tt, w, h, int(c["frames"]))
            run_timed_infer(mgr, parse_args, state, av, mp4, rank, out_dir, tag, mode, "formal-50step", 50, t_start, hook_info, {"cell_id": cid},
                            expected_w=w, expected_h=h, expected_frames=int(c["frames"]))
    finally:
        if dist.is_initialized(): dist.destroy_process_group()

if __name__ == "__main__":
    main()
