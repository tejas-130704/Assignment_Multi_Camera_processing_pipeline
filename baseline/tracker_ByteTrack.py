from supervision import ByteTrack
from supervision import Detections

class Tracker:
    def __init__(self):
        self.tracker = ByteTrack(
            # track_thresh=0.25,
            # match_thresh=0.8,
            # track_buffer=30
        )


    def update(self, results):
        # YOLO returns a list, take first element
        result = results[0]

        # Convert to supervision Detections object
        detections = Detections.from_ultralytics(result)

        tracks = self.tracker.update_with_detections(detections)

        return tracks
