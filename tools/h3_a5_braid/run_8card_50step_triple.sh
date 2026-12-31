#!/usr/bin/env bash
# H3-Braid-RSI v1: Adaptive 8->4 Card 50-Step 100%-Dense-FA Triple Runner (Offline xGen)
set -euo pipefail

OUT_DIR="${1:-/dev/shm/h3_braid_rsi/triple_50step_rain_$(date +%Y%m%d_%H%M%S)}"
NPROC="${H3_NPROC:-8}"
DO_WARMUP="${H3_DO_WARMUP:-1}"
XGEN_ROOT="${XGEN_ROOT:-/mnt/xds/sfs/m00885302/H3/xGen}"
H3_MODEL="${H3_MODEL:-/dev/shm/xgen_diffusers_model}"
H3_DIT="${H3_DIT:-${H3_MODEL}/transformer_ref}"
H3_ADALN="${H3_ADALN:-/dev/shm/h3_braid_rsi/ref2va-51step.safetensors}"
H3_CASE_DIR="${H3_CASE_DIR:-/mnt/xds/sfs/m00885302/H3/rain_umbrella_benchmark_cases_20261220/cases/雨夜撑伞同行_R2VA_5s_5img}"
PLUGIN_DIR="${PLUGIN_DIR:-/dev/shm/h3_braid_rsi/arch-2}"

mkdir -p "$OUT_DIR" /tmp/braid_triton_cache
export TMPDIR=/tmp/braid_triton_cache TRITON_CACHE_DIR=/tmp/braid_triton_cache
export PYTHONPATH="$PLUGIN_DIR:$XGEN_ROOT/x_base:$XGEN_ROOT/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
export XGEN_DEVICE=npu ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export COMBINED_ENABLE=1 TASK_QUEUE_ENABLE=2 MEMORY_FRAGMENTATION=1 ENCRYPTION_WEIGHT=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=256 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=1800 HCCL_DETERMINISTIC=true
export H3_FAST_MEMORY_RELEASE=1 H3_PARALLEL_REF_LOAD=1
export H3_TILES_MP4_OPT=1 H3_MP4_PRESET=ultrafast H3_MP4_CRF=18
export H3_MATMUL_NZ=0 H3_VAE_BATCH_TILES=0
export H3_FUSED_RESIDUAL_NORM=0 H3_FUSED_FINALNORM_OSEND=0
export H3_F2BC_FAST=0 H3_SWIGLU_FAST=0 H3_VAE_ENC_BATCH=0 H3_VAE_VIT_OPT=0
export H3_CACHE_LOCAL_SPAN=1 H3_FAST_TIMESTEPS=1
export H3_VAE_ENCODER_RESIDENT=1 H3_AUDIO_VAE_RESIDENT=1 H3_VAE_DECODER_RESIDENT=1
export H3_TEXT_ENCODER_RESIDENT=1 H3_PREPARE_LATENTS_OVERLAP=0

PRESETS=("P0_stock" "P10_mxfp8_alg1_triton2d" "P10_knap50b_35_mxfp8_15_triton2d")

run_suite() {
    local np="$1" devs="$2"
    export ASCEND_RT_VISIBLE_DEVICES="$devs"
    echo "[TRIPLE-START] ts=$(date -Iseconds) nproc=$np devices=$devs out_dir=$OUT_DIR"
    for preset in "${PRESETS[@]}"; do
        rdir="$OUT_DIR/$preset"
        if [[ -s "$rdir/rain_5s_5img_50step.mp4" && -s "$rdir/metrics.jsonl" ]]; then
            echo "[TRIPLE-PRESET-SKIP-DONE] preset=$preset already complete in $rdir"
            continue
        fi
        rm -rf "$rdir" && mkdir -p "$rdir"
        echo "[TRIPLE-PRESET-BEGIN] preset=$preset nproc=$np ts=$(date -Iseconds)"
        if ! H3_MODEL="$H3_MODEL" H3_DIT="$H3_DIT" H3_ADALN="$H3_ADALN" H3_CASE_DIR="$H3_CASE_DIR" H3_RUN="$rdir" \
            python3 -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node="$np" --master_addr=127.0.0.1 --master_port=29643 --max_restarts=0 \
            "$PLUGIN_DIR/e2e_8card_50step_dense_runner.py" "$preset" "$DO_WARMUP" 2>&1 | tee "$rdir/run.log"; then
            return 1
        fi
        echo "[TRIPLE-PRESET-DONE] preset=$preset nproc=$np ts=$(date -Iseconds)"
    done
    return 0
}

if ! run_suite "$NPROC" "${ASCEND_RT_VISIBLE_DEVICES}"; then
    if [[ "$NPROC" -eq 8 ]] && grep -qE "halSqCqAllocate|EI0007|Resources are exhausted" "$OUT_DIR"/*/run.log 2>/dev/null; then
        echo "[TRIPLE-AUTO-FALLBACK] 8-card hit driver SQ/CQ stream limit (EI0007 on NPU 1); falling back cleanly to 4-card SP4 on devices 4,5,6,7!"
        run_suite 4 "4,5,6,7"
    else
        exit 1
    fi
fi

python3 "$PLUGIN_DIR/eval_video_audio_metrics.py" "$OUT_DIR" 2>&1 | tee "$OUT_DIR/eval.log"
echo "[TRIPLE-ALL-COMPLETE] ts=$(date -Iseconds) out_dir=$OUT_DIR"
