"""Batch h3_quant_audit.py (v2.2) evaluator via --manifest across 24 multi-scene MP4 pairs."""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path

def _pct(vals: list[float], p: float) -> float | None:
    if not vals: return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[idx], 3)

def main() -> None:
    bf16_dir, opt_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    bf16_tag, opt_tag = sys.argv[4], sys.argv[5]
    audit_py = Path(sys.argv[6]) if len(sys.argv) > 6 else (Path(__file__).resolve().parent / "h3_quant_audit.py")
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for ref_mp4 in sorted(bf16_dir.glob(f"{bf16_tag}__*.mp4")):
        cid = ref_mp4.name.split("__", 1)[1][:-4]
        cand_mp4 = opt_dir / f"{opt_tag}__{cid}.mp4"
        if cand_mp4.is_file():
            specs.append({"id": cid, "base": str(ref_mp4), "cand": str(cand_mp4), "sparsity": 0.0})
    man_p = out_dir / "manifest_24.json"
    raw_p = out_dir / "qc_24_raw.json"
    man_p.write_text(json.dumps(specs, indent=2, ensure_ascii=False), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(audit_py), "--manifest", str(man_p), "--evidence-dir", str(out_dir / "evidence"),
         "--workers", str(workers), "--out-json", str(raw_p)],
        check=True,
    )
    items = json.loads(raw_p.read_text(encoding="utf-8")).get("items", [])
    ssims = [float(r["fidelity"]["ssim"]) for r in items if "fidelity" in r]
    all_g = sum(1 for r in items if r.get("alerts") == [] and not r.get("pro_triggers", {}).get("on_flash_pass")
                and all(v == "G" for v in (r.get("grades") or {}).values() if isinstance(v, str) and v != "NA"))
    pro_clean = sum(1 for r in items if r.get("alerts") == [] and not r.get("pro_triggers", {}).get("on_flash_pass"))
    lat_map: dict[str, dict[str, float]] = {}
    for label, d in (("bf16", bf16_dir), ("opt", opt_dir)):
        mj = d / "metrics.jsonl"
        if mj.is_file():
            for line in mj.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec.get("label") == "formal-50step" and rec.get("cell_id"):
                    lat_map.setdefault(rec["cell_id"], {})[label] = float(rec["infer_s"])
    spd = [v["bf16"] / v["opt"] for v in lat_map.values() if "bf16" in v and "opt" in v and v["opt"] > 0]
    opt_s = [v["opt"] for v in lat_map.values() if "opt" in v]
    summary = {
        "total_pairs": len(specs), "audited": len(items), "all_green": all_g, "pro_clean": pro_clean,
        "ssim_min": round(min(ssims), 4) if ssims else None,
        "ssim_mean": round(sum(ssims) / len(ssims), 4) if ssims else None,
        "opt_infer_p50_s": _pct(opt_s, 0.5), "opt_infer_p90_s": _pct(opt_s, 0.9),
        "speedup_p50": _pct(spd, 0.5), "speedup_p90": _pct(spd, 0.9),
    }
    (out_dir / "qc_24_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
