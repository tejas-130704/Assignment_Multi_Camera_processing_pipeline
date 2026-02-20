# detector.py

from ultralytics import YOLO
import supervision as sv
import numpy as np


class Detector:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """
        Returns:
            supervision.Detections
        """

        results = self.model(frame, verbose=False)[0]

        if results.boxes is None:
            return sv.Detections.empty()

        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()

        detections = sv.Detections(
            xyxy=boxes,
            confidence=confs,
            class_id=classes
        )

        return detections
