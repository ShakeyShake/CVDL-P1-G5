"""Export each final run to ONNX, attempt INT8 dynamic quantisation, and verify parity.

For every run (local ConvNeXt plus the six-model cloud set):
  1. Load the committed best.pt into the timm backbone.
  2. Export to ONNX (FP32, opset 17, dynamic batch axis).
  3. Produce an INT8 dynamically-quantised ONNX.
  4. Parity-check ONNX FP32 and INT8 against the PyTorch model on a fixed batch of inputs:
     top-1 agreement and maximum absolute logit difference.
  5. Record file size and CPU latency (batch 1, 4 threads), comparable to phase3_cpu_cost.csv.

Also checks the cloud ensemble decision (mean of temperature-scaled softmax, argmax) agrees
between the PyTorch and ONNX model sets on the same batch.

No dataset images exist in the repo, so parity uses a fixed pseudo-random batch in the
normalised input space. ONNX FP32 must match PyTorch almost exactly (same graph); INT8 is
gated on >= 99% top-1 agreement. A real-image recheck can be added later if the Data folder
becomes available.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

# Make the cvdl_infer package importable when run from serving/export/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvdl_infer import temperature_scaled_probs  # noqa: E402
from cvdl_infer.models import load_model, model_key_for_run  # noqa: E402

DATA = Path("/mnt/user-data/uploads/CVDL-P1-G5")
WEIGHTS = DATA / "serving" / "_weights"
CONFIG = DATA / "final_model" / "Phase 3 - improvements" / "outputs" / "final_inference.json"
OUT = Path("/home/claude/cvdl/serving/export/onnx")
OUT.mkdir(parents=True, exist_ok=True)

LOCAL = "convnext_tiny_lr0.0003_s42_soft_all"
CLOUD = [
    "convnext_tiny_lr0.0003_s42_soft_all",
    "convnext_tiny_lr0.0003_s43_soft_all",
    "convnext_tiny_lr0.0003_s44_soft_all",
    "deit_small_lr0.0001_s42_soft_all",
    "deit_small_lr0.0001_s43_soft_all",
    "deit_small_lr0.0001_s44_soft_all",
]

N_PARITY = 48           # inputs for the parity comparison
CHUNK = 8               # mini-batch for forward passes (keeps CPU memory bounded)
N_TIMING = 50           # timed single-image runs
THREADS = 4             # match phase3_cpu_cost.csv (4 threads)
INT8_GATE = 0.99        # minimum top-1 agreement to accept INT8

rng = np.random.default_rng(42)
PARITY_BATCH = rng.standard_normal((N_PARITY, 3, 224, 224)).astype(np.float32)


def _ort_session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _run_ort(sess, batch: np.ndarray) -> np.ndarray:
    name = sess.get_inputs()[0].name
    out = [sess.run(None, {name: batch[i:i + CHUNK]})[0] for i in range(0, len(batch), CHUNK)]
    return np.concatenate(out, 0)


def _run_pt(model, batch: np.ndarray) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(batch), CHUNK):
            out.append(model(torch.from_numpy(batch[i:i + CHUNK])).numpy())
    return np.concatenate(out, 0)


def _latency_ms(fn, warmup=5, n=N_TIMING) -> float:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t))


def export_run(tag: str) -> dict:
    key = model_key_for_run(tag)
    pt_path = WEIGHTS / tag / "best.pt"
    model = load_model(key, pt_path)

    # PyTorch reference logits (chunked to bound memory).
    pt_logits = _run_pt(model, PARITY_BATCH)

    # FP32 ONNX export.
    fp32 = OUT / f"{tag}.onnx"
    dummy = torch.from_numpy(PARITY_BATCH[:1])
    torch.onnx.export(
        model, dummy, str(fp32), opset_version=17, dynamo=False,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )

    # INT8 dynamic quantisation.
    int8 = OUT / f"{tag}.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    # Parity.
    fp32_logits = _run_ort(_ort_session(fp32), PARITY_BATCH)
    int8_logits = _run_ort(_ort_session(int8), PARITY_BATCH)

    def agree(a):
        return float((a.argmax(1) == pt_logits.argmax(1)).mean())

    def maxdiff(a):
        return float(np.abs(a - pt_logits).max())

    # Latency (batch 1, 4 threads).
    torch.set_num_threads(THREADS)
    one = PARITY_BATCH[:1]
    one_t = torch.from_numpy(one)
    pt_ms = _latency_ms(lambda: model(one_t))
    s32, s8 = _ort_session(fp32), _ort_session(int8)
    fp32_ms = _latency_ms(lambda: _run_ort(s32, one))
    int8_ms = _latency_ms(lambda: _run_ort(s8, one))

    return {
        "tag": tag, "backbone": key,
        "pt_MB": round(pt_path.stat().st_size / 1e6, 1),
        "onnx_fp32_MB": round(fp32.stat().st_size / 1e6, 1),
        "onnx_int8_MB": round(int8.stat().st_size / 1e6, 1),
        "fp32_top1_agree": round(agree(fp32_logits), 4),
        "fp32_max_logit_diff": round(maxdiff(fp32_logits), 6),
        "int8_top1_agree": round(agree(int8_logits), 4),
        "int8_max_logit_diff": round(maxdiff(int8_logits), 4),
        "pt_cpu_ms": round(pt_ms, 2),
        "onnx_fp32_cpu_ms": round(fp32_ms, 2),
        "onnx_int8_cpu_ms": round(int8_ms, 2),
        "int8_pass": agree(int8_logits) >= INT8_GATE,
        "_pt_logits": pt_logits, "_fp32_logits": fp32_logits, "_int8_logits": int8_logits,
    }


def ensemble_decision_parity(rows: dict, cfg: dict) -> dict:
    """Cloud ensemble top-1 agreement (PyTorch vs ONNX FP32 vs ONNX INT8) on the parity batch."""
    T = float(cfg["cloud"]["temperature"])
    pt = temperature_scaled_probs([rows[t]["_pt_logits"] for t in CLOUD], T).argmax(1)
    fp32 = temperature_scaled_probs([rows[t]["_fp32_logits"] for t in CLOUD], T).argmax(1)
    int8 = temperature_scaled_probs([rows[t]["_int8_logits"] for t in CLOUD], T).argmax(1)
    return {
        "cloud_fp32_vs_pt_top1_agree": round(float((fp32 == pt).mean()), 4),
        "cloud_int8_vs_pt_top1_agree": round(float((int8 == pt).mean()), 4),
    }


def main():
    cfg = json.loads(CONFIG.read_text())
    rows = {}
    for tag in CLOUD:
        print(f"[export] {tag} ...", flush=True)
        rows[tag] = export_run(tag)

    ens = ensemble_decision_parity(rows, cfg)

    # Table (drop the heavy logit arrays).
    import csv
    cols = ["tag", "backbone", "pt_MB", "onnx_fp32_MB", "onnx_int8_MB",
            "fp32_top1_agree", "fp32_max_logit_diff", "int8_top1_agree", "int8_max_logit_diff",
            "pt_cpu_ms", "onnx_fp32_cpu_ms", "onnx_int8_cpu_ms", "int8_pass"]
    report = Path("/home/claude/cvdl/serving/export/onnx_parity.csv")
    with report.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for tag in CLOUD:
            w.writerow({c: rows[tag][c] for c in cols})

    print("\n=== PARITY + SIZE + LATENCY (batch 1, 4 threads) ===")
    hdr = f"{'run':40s} {'ptMB':>5} {'f32MB':>6} {'i8MB':>5} {'f32agree':>8} {'f32diff':>9} {'i8agree':>7} {'i8diff':>7} {'ptms':>6} {'f32ms':>6} {'i8ms':>6}"
    print(hdr)
    for tag in CLOUD:
        r = rows[tag]
        print(f"{tag:40s} {r['pt_MB']:>5} {r['onnx_fp32_MB']:>6} {r['onnx_int8_MB']:>5} "
              f"{r['fp32_top1_agree']:>8} {r['fp32_max_logit_diff']:>9} {r['int8_top1_agree']:>7} "
              f"{r['int8_max_logit_diff']:>7} {r['pt_cpu_ms']:>6} {r['onnx_fp32_cpu_ms']:>6} {r['onnx_int8_cpu_ms']:>6}")
    print("\nEnsemble decision parity:", json.dumps(ens))
    print("INT8 gate (>=99% top-1):", {t: rows[t]["int8_pass"] for t in CLOUD})
    json.dump(ens, open("/home/claude/cvdl/serving/export/ensemble_parity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
