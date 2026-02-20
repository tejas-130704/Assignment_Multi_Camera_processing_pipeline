"""
reid_optimized.py  (final)

- Batch extraction: all persons in one frame → one GPU forward pass
- FP16 on GPU
- Returns None for invalid crops (zero-area boxes)
"""

import torch
import torchreid
import cv2
import numpy as np
from typing import List, Optional


class OSNetReID:
    def __init__(self,
                 model_name: str  = "osnet_x0_25",
                 device:     str  = "cuda",
                 use_fp16:   bool = True):

        self.device   = device if torch.cuda.is_available() else "cpu"
        self.use_fp16 = use_fp16 and (self.device == "cuda")

        self.model = torchreid.models.build_model(
            name=model_name, num_classes=1000, pretrained=True
        )
        self.model.eval().to(self.device)

        if self.use_fp16:
            self.model.half()
            print(f"[ReID] FP16 on {self.device}")
        else:
            print(f"[ReID] FP32 on {self.device}")

    def _preprocess(self, crop: np.ndarray) -> torch.Tensor:
        crop = cv2.resize(crop, (128, 256))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t    = torch.from_numpy(crop.transpose(2, 0, 1))
        return t.half() if self.use_fp16 else t

    def extract_batch(self,
                      frame:  np.ndarray,
                      bboxes: np.ndarray) -> List[Optional[np.ndarray]]:
        """One GPU forward pass for all persons in a frame."""
        tensors:       List[torch.Tensor]        = []
        valid_indices: List[int]                 = []
        results:       List[Optional[np.ndarray]] = [None] * len(bboxes)

        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = map(int, bbox)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            tensors.append(self._preprocess(crop))
            valid_indices.append(i)

        if not tensors:
            return results

        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            feats = self.model(batch)

        feats_np = feats.float().cpu().numpy()
        for out_idx, valid_i in enumerate(valid_indices):
            results[valid_i] = feats_np[out_idx]

        return results

    def extract_embedding(self,
                          frame: np.ndarray,
                          bbox:  np.ndarray) -> Optional[np.ndarray]:
        """Single-bbox wrapper for compatibility."""
        return self.extract_batch(frame, bbox[np.newaxis])[0]