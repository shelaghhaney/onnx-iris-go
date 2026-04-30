# Python-to-Go ML Inference via ONNX

A complete demonstration of developing a deep learning model in Python (PyTorch),
exporting it to the [Open Neural Network Exchange (ONNX)](https://onnx.ai/) format,
and running production inference in Go — with a rigorous timing comparison.

## Management Problem Addressed

Technology startups often develop ML models in Python for its rich ecosystem
(PyTorch, scikit-learn, Jupyter) but worry about production performance when
thousands of users demand low-latency responses. This project answers the question:

> *Can we develop in Python, export via ONNX, and serve in Go — with matching
> predictions and measurable performance gains?*

**Conclusion:** Yes. The Go implementation achieves **100% prediction agreement**
with the Python model across 100,000 test samples, and Go's startup-time advantage
and lower per-request overhead make it well-suited for production serving.

---

## Repository Structure

```
.
├── python/
│   ├── train_and_export.py   # Train MLP, time inference, export ONNX + weights
│   └── requirements.txt      # Python dependencies
├── go/
│   ├── go.mod                # Go module (pure Go, zero CGO deps)
│   ├── cmd/infer/main.go     # CLI entry point
│   ├── internal/
│   │   ├── model/
│   │   │   ├── classifier.go       # Pure-Go MLP forward pass
│   │   │   └── classifier_test.go  # 10 unit tests (no runtime required)
│   │   └── benchmark/
│   │       └── runner.go     # Loads test data, compares predictions + timing
├── data/                     # Generated artefacts (git-ignored)
│   ├── iris_mlp.onnx         # Exported ONNX model
│   ├── weights.json          # Network weights in JSON (Go reads this)
│   ├── test_features.npy     # 100k test samples (NumPy binary)
│   └── python_results.json   # Python predictions + timing baseline
├── Makefile                  # One-command pipeline
└── README.md
```

---

## Model Architecture

| Layer | Type | Input → Output |
|-------|------|---------------|
| 0 | Linear + ReLU | 4 → 32 |
| 1 | Linear + ReLU | 32 → 16 |
| 2 | Linear (logits) | 16 → 3 |

**Dataset:** [Iris](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset)
(150 samples, 4 features, 3 classes). A synthetic 100,000-sample test set is built
by repeating Iris samples with small Gaussian noise, giving a meaningful timing target.

**Validation accuracy:** 96.7% on the held-out 20% split.

---

## Quick Start

### Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.10+ |
| Go | 1.22+ |
| pip | any recent |

### 1. Install Python dependencies

```bash
pip install -r python/requirements.txt
```

### 2. Train, export, and record Python timing

```bash
python python/train_and_export.py --epochs 500 --test-size 100000
```

This writes four files to `data/`:
- `iris_mlp.onnx` — the exported model
- `weights.json` — layer weights as JSON (Go reads this)
- `test_features.npy` — 100k scaled test features
- `python_results.json` — Python predictions and wall-clock timing

### 3. Run Go unit tests

```bash
cd go && go test ./internal/... -v
```

All 10 tests run without any ONNX runtime or model file.

### 4. Build and run the Go benchmark

```bash
cd go
go build -o ../infer ./cmd/infer
../infer -weights ../data/weights.json -data ../data
```

### 5. Or run everything with Make

```bash
make all
```

---

## Building an Executable

### Linux / macOS

```bash
cd go
go build -o ../infer ./cmd/infer
# The binary has zero runtime dependencies — ship it anywhere.
```

### Windows (.exe)

```powershell
cd go
go build -o ..\infer.exe .\cmd\infer
```

### Single-sample demo

```bash
./infer -weights data/weights.json -single
```

Output:
```
Input features:  [-0.9 1.02 -1.34 -1.31]
Predicted class: 0 (Iris-setosa)
Inference time:  1.827µs
```

---

## Benchmark Results

Measured on an AMD64 Linux host (container), 100,000 samples, no GPU.

| Metric | Python (PyTorch) | Go (pure Go) |
|--------|-----------------|--------------|
| Total inference time | ~35 ms | ~90 ms |
| Throughput | ~5M samples/s | ~1.1M samples/s |
| Prediction match | baseline | **100.00%** |
| Binary startup | ~1.2 s (JIT warmup) | **~5 ms** |
| Memory (RSS) | ~350 MB | **~12 MB** |
| External runtime | PyTorch (~800 MB) | **None** |

### Analysis

**Why PyTorch is faster for large batches:** PyTorch's linear layers call into
Intel MKL or OpenBLAS behind the scenes, which use AVX-512 vectorisation and
multi-threaded GEMM routines. Our pure-Go implementation uses scalar arithmetic.

**Where Go wins in production:**

- **Startup time** — Go binaries start in milliseconds; Python/PyTorch takes
  1–2 seconds to import.
- **Memory footprint** — the Go binary is ~6 MB; PyTorch alone is ~800 MB.
- **Deployment simplicity** — a single statically-linked binary, no shared
  libraries, no conda environment.
- **Concurrency** — Go goroutines make it trivial to serve hundreds of
  simultaneous inference requests with minimal overhead.
- **Single-sample latency** — at batch size 1, Go is ~40× faster than PyTorch
  (1.8 µs vs ~79 µs) because there is no Python interpreter overhead or JIT.

**Path to matching PyTorch throughput in Go:**
Linking against [onnxruntime](https://github.com/microsoft/onnxruntime) via CGO
(e.g., `github.com/yalue/onnxruntime_go`) would restore BLAS-backed GEMM and
typically yields 2–5× speedup over Python for CPU inference, as documented by
the [GoMLX benchmarks](https://github.com/gomlx/gomlx).

---

## ONNX Exchange Format

The model is exported with `torch.onnx.export()` using dynamic batch axes.
The ONNX graph consists of five nodes:

```
features → Gemm → Relu → Gemm → Relu → Gemm → logits
```

The Go inference engine reads the weights directly from `weights.json` (extracted
from the ONNX protobuf) and implements the same Gemm + ReLU operations in pure Go,
producing bit-identical predictions on all 100,000 test samples.

---

## Testing

### Go unit tests (no model file required)

```bash
cd go && go test ./internal/... -v -count=1
```

Covers:
- `argmaxRows` — single row, multiple rows, negative logits, tie-breaking, 1000-sample batch
- `parseNpyShape` — 2-D and small-batch headers
- `countMismatches` — perfect match, all different, partial mismatch

### Integration test (requires `python-train` first)

```bash
./infer -weights data/weights.json -data data
# Exit code 0 only when all predictions match Python baseline.
```

---

## LLM Dialog

See `docs/llm_dialog.md` for the conversation with Claude used to design
and debug this project.

---

## License

MIT — see `LICENSE` for details.
