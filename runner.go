// Package benchmark loads the test features written by the Python script,
// runs Go-side inference, validates predictions against the Python baseline,
// and returns a side-by-side timing comparison.
package benchmark

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/shelaghhaney/onnx-iris-go/internal/model"
)

// PythonResults mirrors the JSON structure written by train_and_export.py.
type PythonResults struct {
	TimeSec            float64 `json:"python_time_seconds"`
	NSamples           int     `json:"n_samples"`
	Predictions        []int   `json:"predictions"`
	ValidationAccuracy float64 `json:"validation_accuracy"`
}

// Report holds the complete comparison between Python and Go runs.
type Report struct {
	NSamples        int
	PythonTimeSec   float64
	GoTimeSec       float64
	SpeedupFactor   float64
	MismatchedPreds int
	MatchRate       float64
}

// String formats the report as a human-readable table.
func (r *Report) String() string {
	return fmt.Sprintf(`
╔══════════════════════════════════════════════════════════╗
║       Python vs Go Inference Benchmark Report            ║
╠══════════════════════════════════════════════════════════╣
║  Test samples      : %10d                          ║
║  Python time       : %10.2f ms                     ║
║  Go time           : %10.2f ms                     ║
║  Go speedup        : %10.2fx                       ║
║  Prediction match  : %9.2f%%                       ║
╚══════════════════════════════════════════════════════════╝`,
		r.NSamples,
		r.PythonTimeSec*1000,
		r.GoTimeSec*1000,
		r.SpeedupFactor,
		r.MatchRate*100,
	)
}

// Run loads artefacts from dataDir, runs Go inference, and returns a Report.
func Run(weightsPath, dataDir string) (*Report, error) {
	pythonResults, err := loadPythonResults(dataDir + "/python_results.json")
	if err != nil {
		return nil, fmt.Errorf("load python results: %w", err)
	}

	features, nSamples, err := loadNpyFloat32(dataDir + "/test_features.npy")
	if err != nil {
		return nil, fmt.Errorf("load test features: %w", err)
	}
	if nSamples != pythonResults.NSamples {
		return nil, fmt.Errorf(
			"sample count mismatch: npy has %d, json has %d",
			nSamples, pythonResults.NSamples,
		)
	}

	classifier, err := model.New(weightsPath)
	if err != nil {
		return nil, fmt.Errorf("load model from %q: %w", weightsPath, err)
	}

	result, err := classifier.Predict(features, nSamples)
	if err != nil {
		return nil, fmt.Errorf("inference: %w", err)
	}

	mismatches := countMismatches(result.Predictions, pythonResults.Predictions)
	matchRate := 1.0 - float64(mismatches)/float64(nSamples)

	return &Report{
		NSamples:        nSamples,
		PythonTimeSec:   pythonResults.TimeSec,
		GoTimeSec:       result.Duration.Seconds(),
		SpeedupFactor:   pythonResults.TimeSec / result.Duration.Seconds(),
		MismatchedPreds: mismatches,
		MatchRate:       matchRate,
	}, nil
}

// loadPythonResults reads the JSON file produced by train_and_export.py.
func loadPythonResults(path string) (*PythonResults, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var r PythonResults
	return &r, json.Unmarshal(data, &r)
}

// loadNpyFloat32 reads a NumPy .npy file containing a 2-D float32 array
// and returns the flattened data together with the number of rows.
func loadNpyFloat32(path string) ([]float32, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()

	magic := make([]byte, 6)
	if _, err := io.ReadFull(f, magic); err != nil {
		return nil, 0, fmt.Errorf("read magic: %w", err)
	}
	if string(magic) != "\x93NUMPY" {
		return nil, 0, fmt.Errorf("not a NumPy file")
	}

	version := make([]byte, 2)
	if _, err := io.ReadFull(f, version); err != nil {
		return nil, 0, fmt.Errorf("read version: %w", err)
	}

	var headerLen uint32
	if version[0] == 1 {
		var hl uint16
		if err := binary.Read(f, binary.LittleEndian, &hl); err != nil {
			return nil, 0, err
		}
		headerLen = uint32(hl)
	} else {
		if err := binary.Read(f, binary.LittleEndian, &headerLen); err != nil {
			return nil, 0, err
		}
	}

	headerBytes := make([]byte, headerLen)
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return nil, 0, fmt.Errorf("read header: %w", err)
	}

	rows, cols, err := parseNpyShape(string(headerBytes))
	if err != nil {
		return nil, 0, err
	}

	data := make([]float32, rows*cols)
	if err := binary.Read(f, binary.LittleEndian, data); err != nil {
		return nil, 0, fmt.Errorf("read float32 data: %w", err)
	}
	return data, rows, nil
}

// parseNpyShape extracts (rows, cols) from a NumPy header string.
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
		return 0, 0, fmt.Errorf("malformed npy header: no closing parenthesis")
	}
	var r, c int
	if n, _ := fmt.Sscanf(header[start:end], "%d, %d", &r, &c); n == 2 {
		return r, c, nil
	}
	if n, _ := fmt.Sscanf(header[start:end], "%d,", &r); n == 1 {
		return r, 1, nil
	}
	return 0, 0, fmt.Errorf("cannot parse shape from header segment: %q", header[start:end])
}

// countMismatches counts positions where Go and Python predictions differ.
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
