# tracker_bot.py

from ultralytics import YOLO
import supervision as sv
import numpy as np


class BotSortTracker:
    def __init__(self,
                 model_path="yolov8n.pt",
                 tracker_config="botsort_person.yaml"):

        self.model = YOLO(model_path)
        self.tracker_config = tracker_config

    def update(self, frame):
        """
        Input:
            frame (np.ndarray)

        Returns:
            supervision.Detections with tracker_id
        """

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            verbose=False
        )[0]

        if results.boxes.id is None:
            return sv.Detections.empty()

        boxes = results.boxes.xyxy.cpu().numpy()
        ids = results.boxes.id.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)

        detections = sv.Detections(
            xyxy=boxes,
            confidence=confs,
            class_id=classes
        )

        detections.tracker_id = ids

        return detections

        output.tracker_id = np.array(new_ids)

        return output
