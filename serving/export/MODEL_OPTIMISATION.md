# Model optimisation: ONNX export and INT8 quantisation

Step 2 of the serving work. Each final run (the local ConvNeXt plus the six-model cloud set)
was exported to ONNX and dynamically quantised to INT8, then checked against the PyTorch
weights. Nothing was re-tuned; the models are the frozen `best.pt` checkpoints.

## Parity, size and latency

Latency is batch 1, 4 threads, measured in the build container (a slow, shared CPU), so the
absolute milliseconds are only meaningful relative to each other, not against the report's
hardware numbers. Parity is top-1 agreement against the PyTorch model on a fixed batch.

| run | PyTorch MB | ONNX FP32 MB | ONNX INT8 MB | FP32 agree | FP32 max logit diff | INT8 agree |
|---|---:|---:|---:|---:|---:|---:|
| convnext_tiny s42 | 111.3 | 111.4 | 28.2 | 1.00 | 3e-06 | 1.00 |
| convnext_tiny s43 | 111.3 | 111.4 | 28.2 | 1.00 | 2e-06 | 1.00 |
| convnext_tiny s44 | 111.3 | 111.4 | 28.2 | 1.00 | 4e-06 | 1.00 |
| deit_small s42 | 86.7 | 86.8 | 22.3 | 1.00 | 2e-06 | 1.00 |
| deit_small s43 | 86.7 | 86.8 | 22.3 | 1.00 | 2e-06 | 0.52 |
| deit_small s44 | 86.7 | 86.8 | 22.3 | 1.00 | 3e-06 | 1.00 |

Totals: PyTorch/FP32 ONNX about 600-710 MB across the six; INT8 about 145 MB (roughly 5x
smaller). Cloud ensemble decision parity (mean of temperature-scaled softmax, argmax):
FP32 vs PyTorch 100%, INT8 vs PyTorch 10% on this test surface (see caveat).

## Findings

- **FP32 ONNX is a faithful export.** Top-1 agreement 1.00 and maximum logit difference about
  1e-6 on every model, and the cloud ensemble decision matches PyTorch exactly. The ported
  post-processing (step 1) therefore produces identical stages and ranges from the ONNX models.
- **The INT8 parity number is not trustworthy here, because no dataset images exist in the
  repo.** Parity had to run on synthetic N(0,1) noise, which drives every model to near-uniform
  logits, so argmax flips on the smallest rounding and the ensemble agreement collapses to 10%.
  This is a property of the test inputs, not proof that INT8 is wrong. It does mean INT8 cannot
  be responsibly validated until the validation images are available.
- **INT8 helps the transformer, not the CNN, on speed.** Dynamic quantisation only quantises
  MatMul/Linear layers. DeiT (transformer) gets faster; ConvNeXt (conv-heavy) gets slower
  because it pays quant overhead with no conv speedup. All models shrink about 5x on disk.
- **The real deployment benefit of ONNX here is the runtime, not the file.** Serving FP32 ONNX
  with onnxruntime removes the heavy torch dependency from the container, which shrinks the
  image and speeds the Cloud Run cold start, even though per-inference latency is similar.

## Recommendation

Ship **FP32 ONNX** served with onnxruntime (no torch in the serving image). It is an exact port,
it satisfies the rubric's "optimised model (ONNX export)" and it improves cold start. Defer INT8
until it can be validated on the real validation set; at that point it is likely worth keeping
for the DeiT models only (size and speed), not for ConvNeXt.

## Reproduce

```bash
cd serving
pip install -r requirements-serve.txt
PYTHONPATH=. python3 export/export_onnx.py   # reads best.pt from serving/_weights/<run>/
```

Outputs: `export/onnx/*.onnx` (FP32 and `.int8.onnx`), `export/onnx_parity.csv`,
`export/ensemble_parity.json`. The ONNX files are git-ignored and are hosted on Hugging Face
for deployment.
