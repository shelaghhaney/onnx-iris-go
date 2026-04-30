// Package model loads a pre-trained Iris MLP from exported ONNX weights
// and runs batched inference entirely in pure Go — no CGO, no runtime deps.
//
// The supported graph is:
//
//	features -> Gemm -> ReLU -> Gemm -> ReLU -> Gemm -> logits
//
// This covers the exact architecture produced by train_and_export.py.
package model

import (
	"encoding/json"
	"fmt"
	"os"
	"time"
)

// layer holds the weight matrix and bias vector for one Linear (Gemm) layer.
// Weights are stored in row-major order, shape [outFeatures x inFeatures].
type layer struct {
	weight      []float32
	bias        []float32
	inFeatures  int
	outFeatures int
}

// IrisClassifier runs forward inference through a 3-layer MLP.
type IrisClassifier struct {
	layers [3]layer
}

// Result bundles inference output with timing metadata.
type Result struct {
	// Predictions holds the argmax class index for each input sample.
	Predictions []int32
	// Duration is the wall-clock time consumed by the inference call.
	Duration time.Duration
	// Throughput is the number of samples processed per second.
	Throughput float64
}

// weightsFile mirrors the JSON structure written by the Python export helper.
type weightsFile map[string]struct {
	Shape []int     `json:"shape"`
	Data  []float32 `json:"data"`
}

// New loads network weights from a JSON file produced by the Python export
// helper and returns an IrisClassifier ready for inference.
func New(weightsPath string) (*IrisClassifier, error) {
	raw, err := os.ReadFile(weightsPath)
	if err != nil {
		return nil, fmt.Errorf("read weights file %q: %w", weightsPath, err)
	}

	var wf weightsFile
	if err := json.Unmarshal(raw, &wf); err != nil {
		return nil, fmt.Errorf("parse weights JSON: %w", err)
	}

	// Layer names match the ONNX graph initializer names.
	layerNames := [3][2]string{
		{"network.0.weight", "network.0.bias"},
		{"network.2.weight", "network.2.bias"},
		{"network.4.weight", "network.4.bias"},
	}

	var c IrisClassifier
	for i, names := range layerNames {
		wEntry, ok := wf[names[0]]
		if !ok {
			return nil, fmt.Errorf("weight %q not found in weights file", names[0])
		}
		bEntry, ok := wf[names[1]]
		if !ok {
			return nil, fmt.Errorf("bias %q not found in weights file", names[1])
		}
		if len(wEntry.Shape) != 2 {
			return nil, fmt.Errorf("weight %q: expected 2-D shape, got %v", names[0], wEntry.Shape)
		}
		c.layers[i] = layer{
			weight:      wEntry.Data,
			bias:        bEntry.Data,
			outFeatures: wEntry.Shape[0],
			inFeatures:  wEntry.Shape[1],
		}
	}
	return &c, nil
}

// Predict runs forward inference on nSamples feature vectors.
//
// features must be a flat slice of length (nSamples * 4) in row-major order,
// where each row is [sepal_length, sepal_width, petal_length, petal_width]
// after StandardScaler normalisation.
func (c *IrisClassifier) Predict(features []float32, nSamples int) (*Result, error) {
	if len(features) != nSamples*4 {
		return nil, fmt.Errorf(
			"features length %d does not match nSamples*4=%d",
			len(features), nSamples*4,
		)
	}

	start := time.Now()

	// Forward pass: three Gemm layers with ReLU between them.
	h := gemm(features, c.layers[0], nSamples)
	relu(h)
	h = gemm(h, c.layers[1], nSamples)
	relu(h)
	logits := gemm(h, c.layers[2], nSamples)

	preds := argmaxRows(logits, nSamples, c.layers[2].outFeatures)
	duration := time.Since(start)

	return &Result{
		Predictions: preds,
		Duration:    duration,
		Throughput:  float64(nSamples) / duration.Seconds(),
	}, nil
}

// gemm computes output = input @ weight.T + bias for a batch of inputs.
// input:  [nSamples x l.inFeatures]  (row-major)
// weight: [l.outFeatures x l.inFeatures] (row-major, as stored by PyTorch)
// output: [nSamples x l.outFeatures]
func gemm(input []float32, l layer, nSamples int) []float32 {
	out := make([]float32, nSamples*l.outFeatures)
	for s := 0; s < nSamples; s++ {
		inRow := input[s*l.inFeatures : (s+1)*l.inFeatures]
		outRow := out[s*l.outFeatures : (s+1)*l.outFeatures]
		for o := 0; o < l.outFeatures; o++ {
			sum := l.bias[o]
			wRow := l.weight[o*l.inFeatures : (o+1)*l.inFeatures]
			for j := 0; j < l.inFeatures; j++ {
				sum += inRow[j] * wRow[j]
			}
			outRow[o] = sum
		}
	}
	return out
}

// relu applies the ReLU activation in-place: max(0, x).
func relu(x []float32) {
	for i := range x {
		if x[i] < 0 {
			x[i] = 0
		}
	}
}

// argmaxRows returns the column index of the maximum value in each row of a
// row-major float32 matrix with the given number of rows and columns.
func argmaxRows(data []float32, nRows, nCols int) []int32 {
	preds := make([]int32, nRows)
	for row := 0; row < nRows; row++ {
		offset := row * nCols
		maxVal := data[offset]
		maxIdx := int32(0)
		for col := 1; col < nCols; col++ {
			if v := data[offset+col]; v > maxVal {
				maxVal = v
				maxIdx = int32(col)
			}
		}
		preds[row] = maxIdx
	}
	return preds
}
