#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Export RMBG-2.0 to ONNX format.
"""

import torch
import sys
from pathlib import Path

# Add current dir to path to import rmbg_batch utils
sys.path.append(str(Path(__file__).parent))
from rmbg_batch import _load_rmbg2_model

def export_to_onnx(model_id="briaai/RMBG-2.0", output_path="model.onnx"):
    print(f"Loading model: {model_id}...")
    device = torch.device("cpu")
    model = _load_rmbg2_model(model_id, device=device, revision="")
    model.eval()
    
    # Dummy input
    dummy_input = torch.randn(1, 3, 1024, 1024, device=device)
    
    print(f"Exporting to {output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "output": {0: "batch_size", 2: "height", 3: "width"}
        }
    )
    print("Export success!")

if __name__ == "__main__":
    export_to_onnx()
