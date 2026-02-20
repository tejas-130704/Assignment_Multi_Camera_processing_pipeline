"""
export_onnx.py — Export YOLOv8n to ONNX with dynamic batch dimension.

Run this ONCE before starting the pipeline in CPU mode:
    python export_onnx.py

Produces: yolov8n.onnx

KEY: dynamic=True removes the static batch=1 constraint that caused:
    "Got invalid dimensions for input: images index: 0 Got: 4 Expected: 1"

The pipeline (main_v2.py) also calls _ensure_dynamic_onnx() automatically
at startup if the file is missing or was previously exported as static.
You only need to run this manually if you want to pre-export before running.
"""

import os
from ultralytics import YOLO

MODEL_PATH = "yolov8n.pt"
ONNX_PATH  = "yolov8n.onnx"
IMGSZ      = 416

if os.path.exists(ONNX_PATH):
    print(f"Found existing {ONNX_PATH} — checking if dynamic batch...")
    try:
        import onnx
        m   = onnx.load(ONNX_PATH)
        dim = m.graph.input[0].type.tensor_type.shape.dim[0]
        if dim.dim_param != "" or dim.dim_value == 0:
            print("Already dynamic batch. No re-export needed.")
            exit(0)
        else:
            print("Static batch=1 detected — deleting and re-exporting.")
            os.remove(ONNX_PATH)
    except ImportError:
        print("onnx package not found — re-exporting to be safe.")
        os.remove(ONNX_PATH)

print(f"Exporting {MODEL_PATH} → {ONNX_PATH} (dynamic batch, imgsz={IMGSZ})")
model = YOLO(MODEL_PATH)
model.export(
    format   = "onnx",
    imgsz    = IMGSZ,
    simplify = True,
    opset    = 12,
    dynamic  = True,    # ← removes static batch=1 constraint
)
print("Export complete. yolov8n.onnx is ready for main_v2.py")