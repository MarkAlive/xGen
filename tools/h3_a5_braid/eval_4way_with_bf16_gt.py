"""4-Way Video (Windowed SSIM, PSNR, Per-Shot) & Audio (Orthonormal MCD, Log-Mel, Envelope) Audit + Contact Sheet."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


def w_ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    m1, m2 = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    m1s, m2s, m12 = m1 * m1, m2 * m2, m1 * m2
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - m1s
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - m2s
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - m12
    return float(np.mean(((2.0 * m12 + c1) * (2.0 * s12 + c2)) / ((m1s + m2s + c1) * (s1 + s2 + c2))))


def load_frames(mp4: Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def eval_video(ref_f: List[np.ndarray], cand_f: List[np.ndarray]) -> Dict[str, Any]:
    n = min(len(ref_f), len(cand_f))
    psnrs, ssims = [], []
    for i in range(n):
        a, b = ref_f[i].astype(np.float32), cand_f[i].astype(np.float32)
        mse = float(np.mean((a - b) ** 2))
        psnrs.append(100.0 if mse < 1e-10 else 10.0 * math.log10((255.0 ** 2) / mse))
        ssims.append(w_ssim(a, b))
    p, s = np.array(psnrs), np.array(ssims)
    return {
        "frames": n,
        "all_psnr_db": round(float(p.mean()), 3),
        "all_ssim": round(float(s.mean()), 5),
        "ssim_median": round(float(np.median(s)), 5),
        "ssim_p10": round(float(np.percentile(s, 10)), 5),
        "shot1_ssim": round(float(s[5:40].mean()), 5),
        "shot2_ssim": round(float(s[48:80].mean()), 5),
        "shot3_ssim": round(float(s[90:min(122, n)].mean()), 5),
    }


def eval_audio(ref_mp4: Path, cand_mp4: Path, sr: int = 32000) -> Dict[str, Any]:
    def pcm(p: Path) -> np.ndarray:
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
        return np.frombuffer(raw, dtype=np.float32).copy()
    xr, xc = pcm(ref_mp4), pcm(cand_mp4)
    n = min(len(xr), len(xc))
    xr, xc = xr[:n].astype(np.float64), xc[:n].astype(np.float64)
    rr, rc = float(np.sqrt(np.mean(xr ** 2) + 1e-15)), float(np.sqrt(np.mean(xc ** 2) + 1e-15))
    n_fft, hop = 1024, 256
    win = np.hanning(n_fft)
    fr = np.array([np.abs(np.fft.rfft(xr[i:i + n_fft] * win)) for i in range(0, n - n_fft, hop)]) + 1e-7
    fc = np.array([np.abs(np.fft.rfft(xc[i:i + n_fft] * win)) for i in range(0, n - n_fft, hop)]) + 1e-7
    lr, lc = np.log(fr), np.log(fc)
    logspec_cos = float(np.sum(lr * lc) / (np.linalg.norm(lr) * np.linalg.norm(lc) + 1e-12))
    freqs = np.linspace(0, sr / 2.0, fr.shape[1])
    mels = 2595.0 * np.log10(1.0 + freqs / 700.0)
    edges = np.linspace(0.0, mels[-1], 42)
    fb = np.zeros((40, fr.shape[1]))
    for m in range(40):
        l, c, r = edges[m], edges[m + 1], edges[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((mels - l) / (c - l + 1e-9), (r - mels) / (r - c + 1e-9)))
    mr, mc = np.log(fr @ fb.T + 1e-7), np.log(fc @ fb.T + 1e-7)
    logmel_cos = float(np.sum(mr * mc) / (np.linalg.norm(mr) * np.linalg.norm(mc) + 1e-12))
    dct = math.sqrt(2.0 / 40.0) * np.cos(math.pi / 40.0 * (np.arange(40)[None, :] + 0.5) * np.arange(1, 14)[:, None])
    cr_c, cc_c = mr @ dct.T, mc @ dct.T
    mcd_db = float((10.0 / math.log(10.0)) * math.sqrt(2.0) * np.mean(np.sqrt(np.sum((cr_c - cc_c) ** 2, axis=1))))
    ew = int(0.02 * sr)
    er = np.sqrt([np.mean(xr[i:i + ew] ** 2) for i in range(0, n - ew, ew)])
    ec = np.sqrt([np.mean(xc[i:i + ew] ** 2) for i in range(0, n - ew, ew)])
    return {
        "rms_dbfs": round(20.0 * math.log10(rc), 2),
        "loudness_delta_db": round(20.0 * math.log10(rc / rr), 3),
        "logmel_cos": round(logmel_cos, 5),
        "stft_logspec_cos": round(logspec_cos, 5),
        "mcd_orthonormal_db": round(mcd_db, 3),
        "envelope_20ms_corr": round(float(np.corrcoef(er, ec)[0, 1]), 5),
        "waveform_corr": round(float(np.corrcoef(xr, xc)[0, 1]), 5),
    }


def main() -> None:
    root = Path(sys.argv[1])
    names = ["BF16_golden", "P0_stock", "P10_mxfp8_alg1_triton2d", "P10_knap50b_35_mxfp8_15_triton2d"]
    mp4s = {k: root / k / "rain_5s_5img_50step.mp4" for k in names}
    frames = {k: load_frames(mp4s[k]) for k in names}
    out: Dict[str, Any] = {"vs_BF16_golden": {}, "vs_P0_stock": {}}
    for k in names[1:]:
        out["vs_BF16_golden"][k] = {"video": eval_video(frames["BF16_golden"], frames[k]), "audio": eval_audio(mp4s["BF16_golden"], mp4s[k])}
    for k in names[2:]:
        out["vs_P0_stock"][k] = {"video": eval_video(frames["P0_stock"], frames[k]), "audio": eval_audio(mp4s["P0_stock"], mp4s[k])}
    # Build 3-shot x 4-model contact sheet (480x270 per tile -> 1920x810)
    rows_img = []
    for fidx, slabel in [(20, "Shot1 t=0.83s"), (60, "Shot2 t=2.50s"), (104, "Shot3 t=4.33s")]:
        cols_img = []
        for k in names:
            tile = cv2.resize(frames[k][fidx], (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{k[:15]} | {slabel}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cols_img.append(tile)
        rows_img.append(np.hstack(cols_img))
    cv2.imwrite(str(root / "contact_sheet_3shots_4models.png"), np.vstack(rows_img))
    (root / "full_4way_video_audio_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
