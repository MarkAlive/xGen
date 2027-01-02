# MiniMax-H3 Ascend 950DT (A5) Production Optimization Plugin (`tools/h3_a5_braid`)

Zero-intrusion offline `xGen V0.7.3` optimization plugin for **MiniMax-H3 (`Ref2VA`)** on **Ascend 950DT (`dav-3510`, CANN 9.3.0.P253, 100% Dense FA, zero `vllm-omni`)**.

## Production-Admitted Configuration: `P10_mxfp8_alg1_triton2d`

Only **`P10_mxfp8_alg1_triton2d`** is recommended for production deployment (uncalibrated 4-bit `Knap-50%-B` is excluded from default admission pending `SmoothQuant(α=0.5)` calibration hookup).

### Core Optimizations Included
- **Dense Attention (`attn-1/2`)**: `mindiesd.quant_attention(..., fp8_fa_mode=FP8FAMode.C8V16_TILING512)` with exact softmax-invariant `K - mean_S(K)` DC-outlier removal, `block 49 BF16` anchor, and optional post-RoPE `stem12_H128` (`[0..10, 12]`).
- **Matmul (`matmul-1/2`)**: Drop-in `MXFP8Linear` using `npu_dynamic_mx_quant(..., block_size=32, scale_alg=1)` (zero-cost `+1.0~2.2 dB` across 60/60 matrices) + FP32 bias compatibility for `aclnnQuantMatmulV5`.
- **MegaKernel (`mega-1/2`)**: 2D `BLOCK_M=32` Triton `fused_qkv_rope_bnsd_ksum` (`2.708×` S2, `cos=1.0`, free FP32 `k_mean`), full-width `28,672` `npu_swiglu_mx_quant(activate_left=False)` (`3.18 TB/s`), `RefKVSlabCache` (bit-exact `k_ref/v_ref` pre-quant slab), and cross-image `scale_alg=1 -> 0` auto-fallback guard.
- **Zero-Intrusion Integration (`arch-2`)**: `H3A5BraidPlugin` + `install_live_xgen_hooks` (excludes `adaln_proj`, supports `SP8 / SP4 / SP2`, and includes `patch_vae_mxfp8=False` preset option `P11_mxfp8_vae_exact_tail10`).
- **Live Block MegaKernel Wiring (`patch_block_megakernels`)**: When `enable_megakernel=True` and `matmul_mode="mxfp8"`, automatically wires `npu_swiglu_mx_quant(28672, swiglu_mode=0)` → `MXFP8Linear.forward_prequant` inside `ff.forward`, block-level AdaLN+RMSNorm+MXFP8 quant → `fc1.forward_prequant` (with shape/dtype/training fallback to original forward), `precomputed_k_mean` support in `dense_attention_braid`, and readiness detection for `mega2_wave6_triton_2d_h128`. *(Verified live on 8-card `SP8` `a5_16_209`: `50/50` blocks patched, `2500/2500` calls hit.)*

## Verification Summary (`雨夜撑伞同行_R2VA_5s_5img`, 50 Steps, 1344×768×124f)

### 1. Real 8-Card (`SP8`, `a5_16_209`) E2E + `xGen V0.7.4 tools/h3_qc (v2.2)` Dual-Layer Audit (`vs BF16_golden`)

| Preset | 8-Card Time | Peak HBM | `SSIM` (`v2.2`) | `Sharp` / `HF` | Flicker `d2 / alt` | Cut Drift / Melt | Color `C* / L_std / Δp02(late)` | Audio `hf / specMid` | Pro | Gate 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16_golden` | `178.29 s` *(no warmup)* | `69.15 GiB` | `1.0000` | `1.000× / 1.000×` | `1.000 / 1.000` | `0f / 0f` | `1.000 / 1.000 / 0.000` | — | — | Ref |
| `P0_stock` | `96.53 s` (`1.000×`) | `51.46 GiB` | `0.9462 (G)` | `0.999× / 0.999× (G)` | `1.022 / 1.001 (G)` | `0f / 0f` | `1.003 / 1.001 / -0.001 (CLEAN)` | `1.019 / 0.976` | `N []` | `PASS` |
| **`P10_mxfp8_alg1_triton2d`** | **`70.83 s` (`1.363×` vs P0 / `2.517×` vs BF16)** | **`49.83 GiB`** | **`0.8475 (G)`** *(vs P0 `0.8616`)* | **`1.020× / 0.990× (G)`** | **`1.001 / 1.000 (G)`** | **`0f / 0f`** | **`1.008 / 1.005 / -0.001 (CLEAN)`** | **`0.803 / 0.957`** | **`N []`** | **`PASS`** |

### 2. Real 4-Card (`SP4`) E2E + `xGen V0.7.4 tools/h3_qc (v2.2)` Dual-Layer Audit (`vs BF16_golden`)

| Preset | 4-Card Time | Peak HBM | `SSIM` (`v2.2`) | `Sharp` / `HF` | Flicker `d2 / alt` | Cut Drift / Melt | Color `C* / L_std / Δp02(late)` | Pro Trigger | Gate 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16_golden` | `207.93 s` | `61.73 GiB` | `1.0000` | `1.000× / 1.000×` | `1.000 / 1.000` | `0f / 0f` | `1.000 / 1.000 / 0.000` | — | Ref |
| `P0_stock` | `177.28 s` | `52.12 GiB` | `0.9464 (G)` | `1.001× / 1.000× (G)` | `1.049 / 1.021 (G)` | `0f / 0f` | `1.004 / 1.002 / -0.001 (CLEAN)` | `N []` | `PASS` |
| **`P10_mxfp8_alg1_triton2d`** | **`131.85 s` (`1.345×`)** | **`50.24 GiB`** | **`0.8457 (G)`** *(vs P0 `0.8567`)* | **`1.021× / 0.992× (G)`** | **`0.954 / 1.001 (G)`** | **`0f / 0f`** | **`1.009 / 1.005 / -0.004 (CLEAN)`** | **`N []`** | **`PASS`** |

- **Gate 2 Subject/Audio Check**: 2-person identity strictly conserved (no cloning/interpenetration), verbatim ASR `"雨小一点了。走吧，你撑伞。"`, `20ms` audio envelope correlation `0.9970` (`vs P0`), `Log-Mel cos = 0.9868`, `specMid = 0.9571`. The `00:03` early umbrella raise is verified `BASE_INHERITED` (present in `BF16_golden`).
- **8-Card (`SP8`) Audited Strict-Additive Projection (`S2`, 50 steps)**: `74.54 s -> 41.82 s` (`1.782×`); 20-step vs `v0` (`36.65 s`): `17.32 s` (`2.116×`); `2,500`-block full-Softmax resident ODE `x_50`: `66.68 dB / cos=0.99978` (`+5.08 dB` vs Stock INT8 `61.60 dB`).

## Usage (100% Standalone Offline `xGen` Acceptance)

```bash
export H3_MODEL=/path/to/minimax_h3_diffusers_model
export H3_CASE_DIR=/path/to/ref2va_case_dir   # contains prompt.json + ref*.png
bash tools/h3_a5_braid/verify_v8_sp8_standalone.sh /tmp/h3_v8_acceptance
```

The standalone acceptance script automatically builds `h3_fa_bf16_ext` and `h3_fa_m43_ext` from `tools/h3_a5_braid/kernels/dense_fa/` if not already compiled, runs `BF16_warm` (`50/50`) and `v8_A17` (`50/50`) on 8-card `SP8`, and runs `tools/h3_a5_braid/qc/h3_quant_audit.py` (`Gate 1` + `Gate 2` contact sheets) with **zero dependency** on any external repository.

## Files
- `h3_a5_braid_plugin.py` — `BraidConfig`, preset registry, SHA-256 config identity, runtime hook manager
- `h3_a5_braid_ops.py` — `MXFP8Linear`, `DualBankHybridLinear`, fused MX helpers, `RefKVSlabCache`, `install_live_xgen_hooks`
- `mega2_wave6_triton_2d_h128.py` — 2D `BLOCK_M=32` Triton `QKV+RoPE+BNSD+KSum (+H128)` kernels
- `e2e_8card_50step_dense_runner.py` — Adaptive `SP8/SP4/SP2` 50-step Dense-FA runner (includes `transformers 5.x` vision compat & `dist.broadcast` capability guard)
- `eval_4way_with_bf16_gt.py` — Windowed SSIM / PSNR / orthonormal MCD / Log-Mel / 20ms envelope audit & contact sheet generator
- `run_8card_50step_triple.sh` — Turnkey launcher (uses A5-native `ND` format: `H3_MATMUL_NZ=0`, `H3_VAE_BATCH_TILES=0`, `H3_VAE_VIT_OPT=0`)
- `run_xgen_braid.py` — Env-driven CLI wrapper
- `MANIFEST.json` — Verified SHA-256 staging manifest


## H3-Braid-RSI v2 Verified SP8 50-Step Production Presets (`a5_16_209`, `h3_qc v2.2` Zero-Alert)

Always run with **`--text_encoder_tp 8`** and **`H3_VAE_ENC_BATCH=1`** (`te_lm_ms`: `8,907 → 225 ms`, `39.6×`; `vae_encode_ms`: `396 → 129 ms`, `3.08×`). Keep `bf16_attn_anchor_blocks=(0,1,48,49)` + `patch_vae_mxfp8=False` under `--text_encoder_tp 8` to eliminate `TONE_COMPRESS`.

| Preset (`rain_5s_5img`, 50 steps) | E2E (2× repeat) | vs `P0_tetp8` (`88.26 s`) | vs `BF16` (`178.29 s`) | `SSIM` (`BF16`/`P0`) | `h3_qc v2.2` |
|---|---|---|---|---|---|
| `P10_turbo_teacache` (**Mainline v6**) | **`24.040 / 24.053 s`** | **`3.672×`** | **`7.416×`** | `0.8299 / 0.8425` | `ALL G / ALERTS=[] / PRO=False` |
| `P10_balanced_taylorseer` | **`27.548 / 27.803 s`** | **`3.204×`** | **`6.472×`** | `0.8331 / 0.8479` | `ALL G / ALERTS=[] / PRO=False` |
| `P10_strict_ssim85` | **`36.195 / 36.156 s`** | **`2.439×`** | **`4.926×`** | **`0.8483 / 0.8656`** | `ALL G / ALERTS=[] / PRO=False` |
| `P10_iso50_triton` (w/ `te_tp=1`) | `67.230 s` (`61.16 s` w/ `te_tp=8`*) | `1.436×` | `2.652×` | `0.8414` | `ALL G / ALERTS=[] / PRO=False` |

Cross-case verified on `雨夜撑伞同行_R2VA_5s_9img` (`BF16_golden = 151.022 s`): `turbo = 30.556 s (4.942×)`, `balanced = 35.112 s (4.301×)` — both `ALL G / ALERTS=[] / PRO=False`.
Modules added: `h3_a5_braid_v2_hooks.py` (Triton `QKNorm+96dRoPE` + hookless dispatch), `h3_a5_braid_stepcache.py` (adaptive damped `TaylorSeer/TeaCache`). `packed_overlap_a2a` intentionally excluded (bit-exact but slower under `HCCL_DETERMINISTIC=true`).

## Wave 10 `v8` Champion (`A17_sharedqkv_w8a8_t0_a0`, 2027-01-02, Strict 50/50 Iso-50, 100% Dense FA)

| Metric | 8× H200 Bar | `BF16_warm` (`209`) | **`v8 · A17_sharedqkv_w8a8_t0_a0`** |
| :--- | :---: | :---: | :---: |
| `infer_s` (`wall_s`) | `62.90 s` | `101.106 s` (`101.128 s`) | **`59.121 s` (`59.143 s`, `-3.78 s` vs H200, `1.710×` vs BF16)** |
| `SSIM` / `RGB PSNR` | `≥ 0.85` | Ref | **`0.8878 (G)` / `27.05 dB`** |
| `late dp02` / `dp98` / `delta_b` | `≤ +0.006` | `0 / 0 / 0` | **`-0.0064 (G)` / `-0.0044 (G)` / `+0.116`** |
| `cuts` / `drift` / `melt` | `[86]` / `0` / `0` | `[86]` | **`[86]` / `0` / `0f`** |
| `Audio HF` / `specMid` | — | Ref | **`0.906` / `0.9714`** |
| `peak_alloc_gib` | `< 96 GiB` | `78.77 GiB` | **`59.200 GiB`** |
| `h3_qc v2.2` Gate 1 / Gate 2 | `ALL G / PASS` | Ref | **`ALL G / alerts=[] / Pro=N` · `PASS`** |

- **Recipe**: Bit-exact shared-prequant `W8A8 INT8` on `to_q/to_k/to_v/to_out` (`force_int8_projs`) + `FFN MXFP8 (scale_alg=0)` + `100% m43_fused_hif8` Dense FA (`tail_steps=0, bf16_anchors=[]`) + exact `triton_ub_v2` AdaLN & `gate_rms_norm_indexed_triton_ub_v2` + `VAE ViT MXFP8 (scale_alg=0, TileParallel=8)` + `TextEncoder TP=8`.
- **12-Case `Ref2VA` Generalization** (`rain`/`bicycle`/`dance` × `5img`/`1img` × `5s`/`10s`): **`11/12 Pro=N [] (91.7%)`**, **`5/12 ALL G`**, `0` melt frames, **`speedup p50 = 1.707×` / `p90 = 1.775×`**.
- **Runners**: `run_w10_sp8_v8.py`, `run_w10_multiscene_24case_8card.py`, `w10_argv_helper.py`, `h3_v8_dense_ops.py`, `h3_a5_braid_v8_hooks.py`.
