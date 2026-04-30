"""
export_weights.py
-----------------
Reads the exported ONNX model and saves the network weights to a JSON file
that the Go inference program can read.

Usage:
    python python/export_weights.py
"""

import json
import numpy as np
import onnx
from onnx import numpy_helper

model = onnx.load("data/iris_mlp.onnx")

weights = {}
for initializer in model.graph.initializer:
    arr = np.array(numpy_helper.to_array(initializer), dtype=np.float32)
    weights[initializer.name] = {
        "shape": list(arr.shape),
        "data": arr.flatten().tolist()
    }

with open("data/weights.json", "w") as f:
    json.dump(weights, f, indent=2)

print("Saved data/weights.json")
for name, val in weights.items():
    print(f"  {name}: {val['shape']}")
