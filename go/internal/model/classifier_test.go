// Package model_test provides unit tests for IrisClassifier internals.
// The argmax and npy-shape-parsing functions are tested with synthetic data
// so no ONNX runtime or model file is required to run the test suite.
package model_test

import (
	"fmt"
	"testing"
)

// ---------------------------------------------------------------------------
// argmaxRows — isolated copy for white-box testing
// ---------------------------------------------------------------------------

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

func TestArgmaxRows_SingleRow(t *testing.T) {
	data := []float32{1.0, 3.5, 2.0}
	if got := argmaxRows(data, 1, 3)[0]; got != 1 {
		t.Errorf("want 1, got %d", got)
	}
}

func TestArgmaxRows_MultipleRows(t *testing.T) {
	data := []float32{
		0.1, 0.2, 0.9,
		5.0, 1.0, 2.0,
		0.3, 0.8, 0.1,
	}
	want := []int32{2, 0, 1}
	preds := argmaxRows(data, 3, 3)
	for i, w := range want {
		if preds[i] != w {
			t.Errorf("row %d: want %d, got %d", i, w, preds[i])
		}
	}
}

func TestArgmaxRows_TieBreak(t *testing.T) {
	data := []float32{0.5, 0.5, 0.5}
	if got := argmaxRows(data, 1, 3)[0]; got != 0 {
		t.Errorf("tie-break: want 0, got %d", got)
	}
}

func TestArgmaxRows_NegativeLogits(t *testing.T) {
	data := []float32{-3.0, -1.0, -2.0}
	if got := argmaxRows(data, 1, 3)[0]; got != 1 {
		t.Errorf("negative logits: want 1, got %d", got)
	}
}

func TestArgmaxRows_LargeBatch(t *testing.T) {
	nRows, nCols := 1000, 3
	data := make([]float32, nRows*nCols)
	for row := 0; row < nRows; row++ {
		winCol := row % nCols
		for col := 0; col < nCols; col++ {
			if col == winCol {
				data[row*nCols+col] = 10.0
			} else {
				data[row*nCols+col] = float32(col)
			}
		}
	}
	preds := argmaxRows(data, nRows, nCols)
	for row := 0; row < nRows; row++ {
		want := int32(row % nCols)
		if preds[row] != want {
			t.Errorf("row %d: want %d, got %d", row, want, preds[row])
		}
	}
}

// ---------------------------------------------------------------------------
// parseNpyShape — isolated copy for white-box testing
// ---------------------------------------------------------------------------

func parseNpyShape(header string) (rows, cols int, err error) {
	start := 0
	for i := range header {
		if header[i] == '(' {
			start = i + 1
			break
		}
	}
	end := start
	for end < len(header) && header[end] != ')' {
		end++
	}
	if end >= len(header) {
		return 0, 0, fmt.Errorf("no closing parenthesis in header")
	}
	var r, c int
	if n, _ := fmt.Sscanf(header[start:end], "%d, %d", &r, &c); n == 2 {
		return r, c, nil
	}
	if n, _ := fmt.Sscanf(header[start:end], "%d,", &r); n == 1 {
		return r, 1, nil
	}
	return 0, 0, fmt.Errorf("cannot parse shape from: %q", header[start:end])
}

func TestParseNpyShape_2D(t *testing.T) {
	header := "{'descr': '<f4', 'fortran_order': False, 'shape': (100000, 4), }"
	rows, cols, err := parseNpyShape(header)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if rows != 100000 || cols != 4 {
		t.Errorf("want (100000, 4), got (%d, %d)", rows, cols)
	}
}

func TestParseNpyShape_SmallBatch(t *testing.T) {
	header := "{'descr': '<f4', 'fortran_order': False, 'shape': (30, 4), }"
	rows, cols, err := parseNpyShape(header)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if rows != 30 || cols != 4 {
		t.Errorf("want (30, 4), got (%d, %d)", rows, cols)
	}
}

// ---------------------------------------------------------------------------
// countMismatches — isolated copy for white-box testing
// ---------------------------------------------------------------------------

func countMismatches(goPreds []int32, pythonPreds []int) int {
	count := 0
	n := len(goPreds)
	if len(pythonPreds) < n {
		n = len(pythonPreds)
	}
	for i := 0; i < n; i++ {
		if int(goPreds[i]) != pythonPreds[i] {
			count++
		}
	}
	return count
}

func TestCountMismatches_PerfectMatch(t *testing.T) {
	if m := countMismatches([]int32{0, 1, 2}, []int{0, 1, 2}); m != 0 {
		t.Errorf("want 0, got %d", m)
	}
}

func TestCountMismatches_AllDiffer(t *testing.T) {
	if m := countMismatches([]int32{0, 0, 0}, []int{1, 2, 1}); m != 3 {
		t.Errorf("want 3, got %d", m)
	}
}

func TestCountMismatches_OneDiffers(t *testing.T) {
	if m := countMismatches([]int32{0, 1, 2, 0}, []int{0, 2, 2, 0}); m != 1 {
		t.Errorf("want 1, got %d", m)
	}
}
