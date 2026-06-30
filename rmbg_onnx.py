#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run RMBG-2.0 using ONNX Runtime (no PyTorch required).
"""
import os
import sys
import argparse
import numpy as np
import onnxruntime as ort
from PIL import Image

def preprocess_image(image: Image.Image, input_size=(1024, 1024)):
    """Preprocess image for RMBG-2.0 ONNX model."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Resize
    img_resized = image.resize(input_size, Image.BILINEAR)
    
    # To numpy, float32, CHW
    img_np = np.array(img_resized).astype(np.float32)
    img_np = img_np.transpose((2, 0, 1)) # HWC -> CHW
    
    # Normalize (standard ImageNet mean/std)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    
    img_np = (img_np / 255.0 - mean) / std
    
    # Add batch dimension
    img_tensor = np.expand_dims(img_np, axis=0) # 1x3x1024x1024
    return img_tensor, image.size

def postprocess_mask(mask_tensor, original_size):
    """Postprocess output mask from ONNX model."""
    # Squeeze: 1x1x1024x1024 -> 1024x1024
    mask = np.squeeze(mask_tensor)
    
    # Sigmoid equivalent (if output is logits)
    # Note: Check if model output is logits or prob. Usually logits.
    # But usually ONNX models might include sigmoid. Let's check output range.
    # Standard RMBG-2.0 repo code applies sigmoid.
    from scipy.special import expit
    mask = expit(mask) # sigmoid
    
    # Scale to 0-255
    mask = (mask * 255).astype(np.uint8)
    
    # Resize back to original
    mask_pil = Image.fromarray(mask, mode="L")
    mask_pil = mask_pil.resize(original_size, Image.BILINEAR)
    
    return mask_pil

def rmbg_onnx(model_path, input_path, output_path):
    print(f"Loading ONNX model: {model_path}")
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    input_name = session.get_inputs()[0].name
    
    print(f"Processing: {input_path}")
    with Image.open(input_path) as im:
        input_tensor, orig_size = preprocess_image(im)
        
        # Inference
        outputs = session.run(None, {input_name: input_tensor})
        mask_tensor = outputs[0]
        
        # Postprocess
        mask = postprocess_mask(mask_tensor, orig_size)
        
        # Apply mask
        result = im.convert("RGBA")
        result.putalpha(mask)
        result.save(output_path, "PNG")
        print(f"Saved: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python rmbg_onnx.py <model.onnx> <input_image>")
        sys.exit(1)
        
    model = sys.argv[1]
    img = sys.argv[2]
    out = os.path.splitext(img)[0] + "_onnx_out.png"
    
    rmbg_onnx(model, img, out)
