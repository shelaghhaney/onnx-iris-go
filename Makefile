# Makefile for the Python-to-Go ONNX ML pipeline project
# -------------------------------------------------------
# Targets:
#   make python-setup   Install Python dependencies
#   make python-train   Train the model and export ONNX artefacts
#   make go-test        Run Go unit tests (no ONNX runtime needed)
#   make go-build       Compile the Go inference binary
#   make go-run         Run the Go benchmark (requires python-train first)
#   make all            Run the complete end-to-end pipeline
#   make clean          Remove generated artefacts

PYTHON   ?= python3
GO       ?= go
DATA_DIR := data
ONNX_MODEL := $(DATA_DIR)/iris_mlp.onnx
GO_BIN   := go/infer

.PHONY: python-setup python-train go-test go-build go-run all clean

python-setup:
	$(PYTHON) -m pip install -r python/requirements.txt

python-train:
	@mkdir -p $(DATA_DIR)
	$(PYTHON) python/train_and_export.py \
		--epochs 500 \
		--test-size 100000 \
		--output $(ONNX_MODEL)

go-test:
	cd go && $(GO) test ./internal/... -v -count=1

go-build:
	cd go && $(GO) build -o ../$(GO_BIN) ./cmd/infer

go-run: $(ONNX_MODEL)
	./$(GO_BIN) -model $(ONNX_MODEL) -data $(DATA_DIR)

all: python-train go-test go-build go-run

clean:
	rm -f $(ONNX_MODEL) $(DATA_DIR)/python_results.json $(DATA_DIR)/test_features.npy $(GO_BIN)
