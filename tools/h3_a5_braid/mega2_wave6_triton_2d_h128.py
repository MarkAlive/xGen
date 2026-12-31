"""Wave 6 Lane mega-2: 2D Block-Tiled Triton QKNorm+96dRoPE+BNSD+Partial K-Mean (+ optional H128 stem)."""
from __future__ import annotations
import json, math, sys, traceback
import torch
try:
    import torch_npu  # type: ignore
except Exception:
    torch_npu = None
import triton
import triton.language as tl

HEADS, SP_SIZE, P_HEADS, D = 56, 8, 7, 128


def make_h128(device, dtype=torch.bfloat16) -> torch.Tensor:
    h = torch.tensor([[1.0]], device="cpu", dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128.0)).to(device=device, dtype=dtype).contiguous()


@triton.jit
def _qkv_2d_kernel(
    qkv_ptr, qnw_ptr, knw_ptr, cos_ptr, sin_ptr,
    q_out_ptr, k_out_ptr, v_out_ptr, kpart_ptr,
    M, eps, BLOCK_M: tl.constexpr,
):
    pid_m, h = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = rm < M
    o64 = tl.arange(0, 64); mk = o64 < 48; o32 = tl.arange(0, 32)
    m2d = mm[:, None] & mk[None, :]; m2dt = mm[:, None]

    qnw0 = tl.load(qnw_ptr + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    qnw1 = tl.load(qnw_ptr + 48 + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    qnwt = tl.load(qnw_ptr + 96 + o32).to(tl.float32)[None, :]
    knw0 = tl.load(knw_ptr + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    knw1 = tl.load(knw_ptr + 48 + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    knwt = tl.load(knw_ptr + 96 + o32).to(tl.float32)[None, :]

    rb = rm[:, None] * 21504 + h * 128
    q0 = tl.load(qkv_ptr + rb + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    q1 = tl.load(qkv_ptr + rb + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    qt = tl.load(qkv_ptr + rb + 96 + o32[None, :], mask=m2dt, other=0.0).to(tl.float32)
    k0 = tl.load(qkv_ptr + rb + 7168 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    k1 = tl.load(qkv_ptr + rb + 7168 + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    kt = tl.load(qkv_ptr + rb + 7168 + 96 + o32[None, :], mask=m2dt, other=0.0).to(tl.float32)
    v0 = tl.load(qkv_ptr + rb + 14336 + o64[None, :], mask=m2d, other=0.0)
    v1 = tl.load(qkv_ptr + rb + 14336 + 48 + o64[None, :], mask=m2d, other=0.0)
    vt = tl.load(qkv_ptr + rb + 14336 + 96 + o32[None, :], mask=m2dt, other=0.0)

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

    qr0 = (qn0 * c0 - qn1 * s0).to(tl.bfloat16)
    qr1 = (qn1 * c1 + qn0 * s1).to(tl.bfloat16)
    kr0 = (kn0 * c0 - kn1 * s0).to(tl.bfloat16)
    kr1 = (kn1 * c1 + kn0 * s1).to(tl.bfloat16)

    ob = (h * M + rm[:, None]) * 128
    tl.store(q_out_ptr + ob + o64[None, :], qr0, mask=m2d)
    tl.store(q_out_ptr + ob + 48 + o64[None, :], qr1, mask=m2d)
    tl.store(q_out_ptr + ob + 96 + o32[None, :], qnt, mask=m2dt)
    tl.store(k_out_ptr + ob + o64[None, :], kr0, mask=m2d)
    tl.store(k_out_ptr + ob + 48 + o64[None, :], kr1, mask=m2d)
    tl.store(k_out_ptr + ob + 96 + o32[None, :], knt, mask=m2dt)
    tl.store(v_out_ptr + ob + o64[None, :], v0, mask=m2d)
    tl.store(v_out_ptr + ob + 48 + o64[None, :], v1, mask=m2d)
    tl.store(v_out_ptr + ob + 96 + o32[None, :], vt, mask=m2dt)

    kb = (pid_m * 56 + h) * 128
    tl.store(kpart_ptr + kb + o64, tl.sum(kr0.to(tl.float32), axis=0), mask=mk)
    tl.store(kpart_ptr + kb + 48 + o64, tl.sum(kr1.to(tl.float32), axis=0), mask=mk)
    tl.store(kpart_ptr + kb + 96 + o32, tl.sum(knt.to(tl.float32), axis=0))


@triton.jit
def _qkv_2d_h128_kernel(
    qkv_ptr, qnw_ptr, knw_ptr, cos_ptr, sin_ptr,
    h0_ptr, h1_ptr, ht_ptr,
    q_out_ptr, k_out_ptr, v_out_ptr, kpart_ptr,
    M, eps, BLOCK_M: tl.constexpr,
):
    pid_m, h = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = rm < M
    o64 = tl.arange(0, 64); mk = o64 < 48; o32 = tl.arange(0, 32); o128 = tl.arange(0, 128)
    m2d = mm[:, None] & mk[None, :]; m2dt = mm[:, None]

    qnw0 = tl.load(qnw_ptr + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    qnw1 = tl.load(qnw_ptr + 48 + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    qnwt = tl.load(qnw_ptr + 96 + o32).to(tl.float32)[None, :]
    knw0 = tl.load(knw_ptr + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    knw1 = tl.load(knw_ptr + 48 + o64, mask=mk, other=0.0).to(tl.float32)[None, :]
    knwt = tl.load(knw_ptr + 96 + o32).to(tl.float32)[None, :]

    rb = rm[:, None] * 21504 + h * 128
    q0 = tl.load(qkv_ptr + rb + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    q1 = tl.load(qkv_ptr + rb + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    qt = tl.load(qkv_ptr + rb + 96 + o32[None, :], mask=m2dt, other=0.0).to(tl.float32)
    k0 = tl.load(qkv_ptr + rb + 7168 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    k1 = tl.load(qkv_ptr + rb + 7168 + 48 + o64[None, :], mask=m2d, other=0.0).to(tl.float32)
    kt = tl.load(qkv_ptr + rb + 7168 + 96 + o32[None, :], mask=m2dt, other=0.0).to(tl.float32)
    v_full = tl.load(qkv_ptr + rb + 14336 + o128[None, :], mask=mm[:, None], other=0.0)

    rq = tl.rsqrt((tl.sum(q0 * q0 + q1 * q1, axis=1) + tl.sum(qt * qt, axis=1)) * (1.0 / 128.0) + eps)[:, None]
    rk = tl.rsqrt((tl.sum(k0 * k0 + k1 * k1, axis=1) + tl.sum(kt * kt, axis=1)) * (1.0 / 128.0) + eps)[:, None]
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

    qr0 = (qn0 * c0 - qn1 * s0).to(tl.bfloat16)
    qr1 = (qn1 * c1 + qn0 * s1).to(tl.bfloat16)
    kr0 = (kn0 * c0 - kn1 * s0).to(tl.bfloat16)
    kr1 = (kn1 * c1 + kn0 * s1).to(tl.bfloat16)

    h0 = tl.load(h0_ptr + o64[:, None] * 128 + o128[None, :])
    h1 = tl.load(h1_ptr + o64[:, None] * 128 + o128[None, :])
    ht = tl.load(ht_ptr + o32[:, None] * 128 + o128[None, :])
    q_rot = (tl.dot(qr0, h0) + tl.dot(qr1, h1) + tl.dot(qnt, ht)).to(tl.bfloat16)
    k_rot_f = tl.dot(kr0, h0) + tl.dot(kr1, h1) + tl.dot(knt, ht)
    k_rot = k_rot_f.to(tl.bfloat16)

    ob = (h * M + rm[:, None]) * 128
    tl.store(q_out_ptr + ob + o128[None, :], q_rot, mask=mm[:, None])
    tl.store(k_out_ptr + ob + o128[None, :], k_rot, mask=mm[:, None])
    tl.store(v_out_ptr + ob + o128[None, :], v_full, mask=mm[:, None])
    tl.store(kpart_ptr + (pid_m * 56 + h) * 128 + o128, tl.sum(k_rot.to(tl.float32), axis=0))


def stock_xgen(qkv, qn_w, kn_w, cos, sin, h128=None, eps=1e-5):
    M = qkv.shape[0]
    q, k, v = qkv.split(7168, dim=-1)
    q = torch_npu.npu_rms_norm(q.reshape(M, HEADS, D), qn_w, epsilon=eps)[0]
    k = torch_npu.npu_rms_norm(k.reshape(M, HEADS, D), kn_w, epsilon=eps)[0]
    v = v.reshape(M, HEADS, D)
    cs, sn = cos.view(M, 1, 96), sin.view(M, 1, 96)
    def rope(x):
        xr, xp = x[..., :96].float(), x[..., 96:]
        x0, x1 = xr[..., :48], xr[..., 48:]
        rot = torch.cat([x0 * cs[..., :48] - x1 * sn[..., :48], x1 * cs[..., 48:] + x0 * sn[..., 48:]], dim=-1).to(x.dtype)
        return torch.cat([rot, xp], dim=-1)
    qr, kr = rope(q), rope(k)
    if h128 is not None:
        qr = (qr @ h128)
        kr = (kr @ h128)
    qb = qr.permute(1, 0, 2).contiguous().view(SP_SIZE, P_HEADS, M, D)
    kb = kr.permute(1, 0, 2).contiguous().view(SP_SIZE, P_HEADS, M, D)
    vb = v.permute(1, 0, 2).contiguous().view(SP_SIZE, P_HEADS, M, D)
    k_mean = kb.float().mean(dim=2).view(HEADS, D)
    return qb, kb, vb, k_mean


def run_wave6():
    sys.path.insert(0, "/dev/shm/h3_braid_rsi")
    from frozen_eval_contract import SHAPES_SP8, BLOCKS_50STEPS, paired_time_ms, accuracy_metrics
    torch.npu.set_device(0)
    torch.manual_seed(42)
    dev = "npu:0"
    qn_w = torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
    kn_w = torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
    h128 = make_h128(dev, torch.bfloat16)
    h0 = torch.zeros(64, 128, device=dev, dtype=torch.bfloat16); h0[:48] = h128[:48]
    h1 = torch.zeros(64, 128, device=dev, dtype=torch.bfloat16); h1[:48] = h128[48:96]
    ht = h128[96:128].contiguous()
    results = {"lane": "mega-2", "wave": 6, "host": "A5_16_200", "container": "m00885302_h3_a5_200", "npu_physical": 7, "trials": []}

    for sname, (M, S) in SHAPES_SP8.items():
        qkv = torch.randn(M, 21504, device=dev, dtype=torch.bfloat16) * 0.5
        cos = torch.randn(M, 96, device=dev, dtype=torch.float32)
        sin = torch.randn(M, 96, device=dev, dtype=torch.float32)
        s_fn = lambda: stock_xgen(qkv, qn_w, kn_w, cos, sin, h128=None)
        rq, rk, rv, rkm = s_fn()
        for bm in (16, 32, 64):
            rec = {"kernel": f"triton_2d_qkv_bnsd_ksum_bm{bm}", "shape": sname, "M": M, "S": S, "block_m": bm}
            try:
                def cand():
                    n_m = triton.cdiv(M, bm)
                    qb = torch.empty((HEADS, M, D), device=dev, dtype=torch.bfloat16)
                    kb = torch.empty((HEADS, M, D), device=dev, dtype=torch.bfloat16)
                    vb = torch.empty((HEADS, M, D), device=dev, dtype=torch.bfloat16)
                    kp = torch.empty((n_m, HEADS, D), device=dev, dtype=torch.float32)
                    _qkv_2d_kernel[(n_m, HEADS)](qkv, qn_w, kn_w, cos, sin, qb, kb, vb, kp, M, 1e-5, BLOCK_M=bm)
                    return qb.view(SP_SIZE, P_HEADS, M, D), kb.view(SP_SIZE, P_HEADS, M, D), vb.view(SP_SIZE, P_HEADS, M, D), kp.sum(dim=0) * (1.0 / M)
                cq, ck, cv, ckm = cand()
                rec["acc_q"] = accuracy_metrics(rq, cq); rec["acc_k"] = accuracy_metrics(rk, ck)
                rec["acc_v"] = accuracy_metrics(rv, cv); rec["acc_kmean"] = accuracy_metrics(rkm, ckm)
                ts, tc = paired_time_ms(s_fn, cand, warmup=5, iters=16)
                rec.update({"stock_ms": round(ts, 4), "cand_ms": round(tc, 4), "speedup": round(ts / tc, 3),
                            "save_2500_ms": round((ts - tc) * BLOCKS_50STEPS, 1), "status": "ok"})
            except Exception as e:
                rec.update({"status": "error", "error": f"{type(e).__name__}: {e}"})
            results["trials"].append(rec); print(json.dumps(rec), flush=True)
        # Bonus H128 fused stem
        sh_fn = lambda: stock_xgen(qkv, qn_w, kn_w, cos, sin, h128=h128)
        rqh, rkh, rvh, rkmh = sh_fn()
        for bm in (16, 32):
            rec = {"kernel": f"triton_2d_h128_stem_bm{bm}", "shape": sname, "M": M, "S": S, "block_m": bm}
            try:
                def cand_h():
                    n_m = triton.cdiv(M, bm)
                    qb = torch.empty((HEADS, M, D), device=dev, dtype=torch.bfloat16)
                    kb = torch.empty((HEADS, M, D), device=dev, dtype=torch.bfloat16)
                    vb = torch.empty((HEADS, M, D), device=dev, dtype=torch.bfloat16)
                    kp = torch.empty((n_m, HEADS, D), device=dev, dtype=torch.float32)
                    _qkv_2d_h128_kernel[(n_m, HEADS)](qkv, qn_w, kn_w, cos, sin, h0, h1, ht, qb, kb, vb, kp, M, 1e-5, BLOCK_M=bm)
                    return qb.view(SP_SIZE, P_HEADS, M, D), kb.view(SP_SIZE, P_HEADS, M, D), vb.view(SP_SIZE, P_HEADS, M, D), kp.sum(dim=0) * (1.0 / M)
                cq, ck, cv, ckm = cand_h()
                rec["acc_q"] = accuracy_metrics(rqh, cq); rec["acc_k"] = accuracy_metrics(rkh, ck)
                rec["acc_v"] = accuracy_metrics(rvh, cv); rec["acc_kmean"] = accuracy_metrics(rkmh, ckm)
                ts, tc = paired_time_ms(sh_fn, cand_h, warmup=5, iters=16)
                rec.update({"stock_ms": round(ts, 4), "cand_ms": round(tc, 4), "speedup": round(ts / tc, 3),
                            "save_2500_ms": round((ts - tc) * BLOCKS_50STEPS, 1), "status": "ok"})
            except Exception as e:
                rec.update({"status": "error", "error": f"{type(e).__name__}: {e}"})
            results["trials"].append(rec); print(json.dumps(rec), flush=True)
        with open("/tmp/h3_braid_mega2/mega2_wave6_out.json", "w") as f:
            json.dump(results, f, indent=2)
    print("DONE_WAVE6", flush=True)


if __name__ == "__main__":
    run_wave6()
