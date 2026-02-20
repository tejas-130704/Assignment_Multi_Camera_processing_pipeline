import cv2
import time
import numpy as np
import os
from detector import Detector
# from tracker import Tracker
from supervision import BoxAnnotator, LabelAnnotator
from metrics import MetricsEvaluator
from zone_analytics import ZoneAnalytics
from tracker_bot import BotSortTracker

tracker = BotSortTracker(
    tracker_config="botsort_person.yaml"
)
# --------------------------------------------------------
# Initialize
# --------------------------------------------------------
VID_NAME = "vid.webm"
detector = Detector()
# tracker = Tracker()
box_annotator = BoxAnnotator()
label_annotator = LabelAnnotator()
metrics = MetricsEvaluator()

cap = cv2.VideoCapture(f"videos/{VID_NAME}")

ret, frame = cap.read()
if not ret:
    raise ValueError("Video could not be read")

height, width = frame.shape[:2]
fps = int(cap.get(cv2.CAP_PROP_FPS))


os.makedirs(f"output/{VID_NAME}", exist_ok=True)
# --------------------------------------------------------
# Define 4 Zones (example layout)
# --------------------------------------------------------

# zones = {
#     "entrance": np.array([[0, 0], [width//2, 0], [width//2, height//2], [0, height//2]]),
#     "aisle_left": np.array([[width//2, 0], [width, 0], [width, height//2], [width//2, height//2]]),
#     "aisle_right": np.array([[0, height//2], [width//2, height//2], [width//2, height], [0, height]]),
#     "checkout": np.array([[width//2, height//2], [width, height//2], [width, height], [width//2, height]])
# }
zones= {
    "no-zones" : np.array([[0, 0], [width, 0], [width, height], [0, height]])
}

analytics = ZoneAnalytics(
    frame_shape=(height, width),
    zones_dict=zones,
    fps=fps,
    interval_sec=5,
    sigma=25
)

# Reset video
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# Output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(f"output/{VID_NAME}/annotated.mp4", fourcc, fps, (width, height))

os.makedirs("output", exist_ok=True)

metrics.start()
frame_count = 0

# --------------------------------------------------------
# Processing Loop
# --------------------------------------------------------
all_reports = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    capture_time = time.time()

    tracks = tracker.update(frame)


    # Filter only PERSON class (class_id == 0)
    person_mask = tracks.class_id == 0
    person_tracks = tracks[person_mask]

    heatmap_img, report = analytics.update(person_tracks)

    # Annotate
    annotated_frame = box_annotator.annotate(
        scene=frame.copy(),
        detections=person_tracks
    )

    labels = [f"ID {tid}" for tid in person_tracks.tracker_id]

    annotated_frame = label_annotator.annotate(
        scene=annotated_frame,
        detections=person_tracks,
        labels=labels
    )

    # Overlay heatmap when ready
    if heatmap_img is not None:
        overlay = cv2.addWeighted(
            annotated_frame, 0.6,
            heatmap_img, 0.4,
            0
        )

        cv2.imwrite(f"output/{VID_NAME}/heatmap_{frame_count}.jpg", heatmap_img)
        print(report)
        if report is not None:
            all_reports.append(report)

        out.write(overlay)
    else:
        out.write(annotated_frame)

    metrics.update(
        camera_id="cam1",
        capture_time=capture_time
    )

    frame_count += 1

# --------------------------------------------------------

cap.release()
out.release()
metrics.stop()

final_metrics = metrics.save(f"output/{VID_NAME}/baseline_metrics.json")
import json

with open(f"output/{VID_NAME}/zone_reports.json", "w") as f:
    json.dump(all_reports, f, indent=4)

print("All zone reports saved to output/zone_reports.json")

print(final_metrics)
print("Annotated video saved as 'output/annotated_output.mp4'")
print(f"Total frames processed: {frame_count}")
