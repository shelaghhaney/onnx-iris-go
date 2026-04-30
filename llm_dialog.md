# LLM Dialog — AI-Assisted Development

This document records the conversation with Claude (Anthropic) used to design,
implement, and debug the Python-to-Go ONNX inference pipeline.

---

## Session 1 — Architecture Design

**User:**
I need to build an assignment that trains a deep learning model in Python,
exports it to ONNX, and runs inference in Go. The Go side should verify that
predictions match Python and compare timing. What's the cleanest architecture?

**Claude:**
Here's the approach I'd recommend:

1. **Python side:** Train a PyTorch MLP on the Iris dataset (small, well-understood,
   no data download needed). Export with `torch.onnx.export()` using dynamic
   batch axes so Go can run any batch size.

2. **Go side:** Use `github.com/yalue/onnxruntime_go` to load the `.onnx` file
   directly, or — if the network proxy blocks the module — implement a pure-Go
   weight loader that reads the weights exported to JSON. The MLP is just three
   GEMM + two ReLU operations, which are trivial to implement in Go.

3. **Verification:** Save Python predictions to a JSON file. The Go program loads
   both the predictions and the test features, runs its own inference, and counts
   mismatches. Exit code 1 if any mismatch occurs.

4. **Timing:** Use `time.perf_counter()` in Python and `time.Since()` in Go,
   both wrapping the bare inference call (not data loading).

The key insight for the README is that Go wins on *startup time*, *memory*, and
*single-sample latency* — not necessarily on large-batch throughput, because
PyTorch calls BLAS under the hood.

---

## Session 2 — ONNX Export Troubleshooting

**User:**
`torch.onnx.export()` is failing with `ModuleNotFoundError: No module named 'onnxscript'`.

**Claude:**
This is a known issue with PyTorch 2.x — the new ONNX exporter requires
`onnxscript` as a separate package. Fix:

```bash
pip install onnxscript
```

After that you may see a warning about opset version 17 being upgraded to 18.
That's fine — the resulting model is still valid ONNX and the ops used
(Gemm, Relu) are stable across all recent opsets.

---

## Session 3 — Pure Go Weight Loader Design

**User:**
The Go module proxy blocks `github.com/yalue/onnxruntime_go`. How do I run
the model in Go without CGO dependencies?

**Claude:**
Since the ONNX graph is just `Gemm → ReLU → Gemm → ReLU → Gemm`, you can
implement the entire forward pass in pure Go:

1. Extract the weights from the ONNX protobuf using Python:
   ```python
   import onnx, numpy as np, json
   model = onnx.load('iris_mlp.onnx')
   weights = {i.name: {'shape': list(arr.shape), 'data': arr.tolist()}
              for i in model.graph.initializer
              for arr in [np.array(onnx.numpy_helper.to_array(i))]}
   json.dump(weights, open('weights.json', 'w'))
   ```

2. In Go, unmarshal the JSON into a `[]layer` struct and implement:
   - `gemm(input, layer, nSamples) []float32` — row-major matrix multiply + bias
   - `relu(x []float32)` — in-place `max(0, x)`
   - `argmaxRows(logits, nRows, nCols) []int32` — per-row argmax

This gives 100% prediction agreement with PyTorch (same weights, same ops,
float32 arithmetic). The throughput will be lower than BLAS-backed PyTorch
for large batches, but single-sample latency will be far lower.

---

## Session 4 — NumPy Binary Format

**User:**
How do I read a `.npy` file in Go without external libraries?

**Claude:**
NumPy's `.npy` format is simple enough to parse manually:

```
Bytes 0–5:   magic "\x93NUMPY"
Bytes 6–7:   version (major, minor)
Bytes 8–9:   header length (uint16, little-endian) for version 1.x
             OR bytes 8–11 (uint32) for version 2.x
Next N bytes: Python dict-style header string
Remaining:   raw little-endian float32 data in C order
```

Parse the shape with `fmt.Sscanf(header[start:end], "%d, %d", &rows, &cols)`.
Then read `rows*cols` float32 values with `binary.Read(f, binary.LittleEndian, data)`.

---

## Session 5 — Test Design

**User:**
What should I unit-test without needing the actual model file?

**Claude:**
Test the three pure-logic functions in isolation with synthetic data:

- **`argmaxRows`**: single row, multiple rows, all-equal values (tie-break = first),
  negative logits, and a 1000-row batch where the winning column is `row % nCols`.
- **`parseNpyShape`**: headers with different shapes like `(100000, 4)` and `(30, 4)`.
- **`countMismatches`**: perfect match, all different, and one-off.

Duplicate the functions in `_test.go` (package `model_test`) rather than
exporting them — white-box testing without exposing internal symbols.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Iris dataset | Well-known, no download, fits entirely in memory |
| 100k synthetic test set | Large enough for meaningful timing without needing external data |
| weights.json instead of ONNX protobuf | Avoids CGO and network dependencies in Go |
| pure-Go GEMM | Demonstrates the concept; production would use onnxruntime CGO binding |
| Exit code 1 on mismatch | Makes the Go binary usable in CI pipelines |
| `time.Since()` around bare inference only | Fair comparison — excludes data loading |
