"""
tracker_bot_optimized.py  (final)

- FP16 on GPU  (half=True passed to YOLO)
- ONNX Runtime on CPU (auto-exported on first run)
- imgsz=416   (smaller input → faster, minimal accuracy loss for pedestrian detection)
- conf=0.35   (fewer false positives entering the tracker)

Note: Each camera MUST have its own BotSortTracker instance.
      Tracker holds per-camera Kalman state — never share across cameras.
"""

import os
import torch
from ultralytics import YOLO
import supervision as sv
import numpy as np


class BotSortTracker:
    def __init__(self,
                 model_path:     str   = "yolov8n.pt",
                 tracker_config: str   = "botsort_person.yaml",
                 use_fp16:       bool  = True,
                 imgsz:          int   = 416,
                 conf:           float = 0.35):

        self.use_fp16 = use_fp16 and torch.cuda.is_available()
        self.imgsz    = imgsz
        self.conf     = conf
        self.tracker_config = tracker_config

        if self.use_fp16:
            self.model  = YOLO(model_path)
            self.device = "cuda"
            print(f"[Tracker] GPU/FP16 — {model_path}")
        else:
            onnx_path = model_path.replace(".pt", ".onnx")
            if not os.path.exists(onnx_path):
                print(f"[Tracker] Exporting ONNX → {onnx_path}")
                YOLO(model_path).export(format="onnx", imgsz=imgsz,
                                        simplify=True, opset=12)
            self.model  = YOLO(onnx_path)
            self.device = "cpu"
            print(f"[Tracker] CPU/ONNX — {onnx_path}")

    def update(self, frame: np.ndarray) -> sv.Detections:
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            verbose=False,
            imgsz=self.imgsz,
            conf=self.conf,
            half=self.use_fp16,
            device=self.device,
        )[0]

        if results.boxes.id is None:
            return sv.Detections.empty()

        detections = sv.Detections(
            xyxy=results.boxes.xyxy.cpu().numpy(),
            confidence=results.boxes.conf.cpu().numpy(),
            class_id=results.boxes.cls.cpu().numpy().astype(int),
        )
        detections.tracker_id = results.boxes.id.cpu().numpy().astype(int)
        return detections