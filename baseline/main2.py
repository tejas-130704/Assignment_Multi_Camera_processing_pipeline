import cv2
import time
import numpy as np
import os
import json

from supervision import BoxAnnotator, LabelAnnotator
from metrics import MetricsEvaluator
from zone_analytics import ZoneAnalytics
from tracker_bot import BotSortTracker
from reid import OSNetReID
from global_identity_manager import GlobalTrackRegistry


# --------------------------------------------------------
# CONFIG
# --------------------------------------------------------

VIDEO_SOURCES = {
    "cam1": "videos/vid.webm",
    "cam2": "videos/vid1.webm"
}

BASE_OUTPUT_DIR = "output/MultiCamOutput"

os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------
# INITIALIZE GLOBAL SYSTEMS
# --------------------------------------------------------

reid = OSNetReID()
registry = GlobalTrackRegistry()

box_annotator = BoxAnnotator()
label_annotator = LabelAnnotator()


# --------------------------------------------------------
# PROCESS EACH CAMERA
# --------------------------------------------------------

def process_camera(cam_id, video_path):

    print(f"\nProcessing {cam_id}")

    cap = cv2.VideoCapture(video_path)

    ret, frame = cap.read()
    if not ret:
        print(f"{cam_id} could not be opened.")
        return

    height, width = frame.shape[:2]
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    cam_output_dir = os.path.join(BASE_OUTPUT_DIR, cam_id)
    os.makedirs(cam_output_dir, exist_ok=True)

    # Tracker per camera
    tracker = BotSortTracker()


    # zones = {
    #     "entrance": np.array([[0, 0], [width//2, 0], [width//2, height//2], [0, height//2]]),
    #     "aisle_left": np.array([[width//2, 0], [width, 0], [width, height//2], [width//2, height//2]]),
    #     "aisle_right": np.array([[0, height//2], [width//2, height//2], [width//2, height], [0, height]]),
    #     "checkout": np.array([[width//2, height//2], [width, height//2], [width, height], [width//2, height]])
    # }

    # Zone setup
    zones = {
        "no-zones": np.array([[0, 0], [width, 0], [width, height], [0, height]])
    }

    analytics = ZoneAnalytics(
        frame_shape=(height, width),
        zones_dict=zones,
        fps=fps,
        interval_sec=5,
        sigma=25
    )

    # Output writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(
        os.path.join(cam_output_dir, "annotated.mp4"),
        fourcc,
        fps,
        (width, height)
    )

    metrics = MetricsEvaluator()
    metrics.start()

    frame_count = 0
    all_reports = []
    total_persons_seen = set()       # unique global IDs seen across all frames
    per_frame_detections = []        # number of persons detected per frame
    pipeline_start_time = time.time()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        capture_time = time.time()

        # Local tracking
        tracks = tracker.update(frame)

        if tracks is None:
            continue

        # Person filter
        person_mask = tracks.class_id == 0
        person_tracks = tracks[person_mask]

        per_frame_detections.append(len(person_tracks))

        # --------------------------------------------------
        # GLOBAL MATCHING
        # --------------------------------------------------

        global_ids = []

        for i, bbox in enumerate(person_tracks.xyxy):

            embedding = reid.extract_embedding(frame, bbox)

            if embedding is None:
                global_ids.append(person_tracks.tracker_id[i])
                continue

            track_id = registry.get_track_id(embedding)

            if track_id is None:
                global_ids.append(person_tracks.tracker_id[i])
                continue
            
            global_ids.append(track_id)

            # Track unique persons seen in session
            if track_id is not None:
                total_persons_seen.add(str(track_id))

            if track_id is not None:
                label = f"{str(track_id)}"
            else:
                label = "NA"

            # Add global label to annotation
            x1, y1, x2, y2 = map(int, bbox)
            cv2.putText(
                frame,
                label,
                (x1, y2 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2
            )
        
        # Update tracker_ids for annotation
        person_tracks.tracker_id = np.array(global_ids)

        # --------------------------------------------------
        # ZONE ANALYTICS
        # --------------------------------------------------

        heatmap_img, report = analytics.update(person_tracks)

        # Annotate with global IDs
        labels = [
            f"ID {tid}"
            for tid in person_tracks.tracker_id
        ]

        annotated_frame = box_annotator.annotate(
            scene=frame.copy(),
            detections=person_tracks
        )

        annotated_frame = label_annotator.annotate(
            scene=annotated_frame,
            detections=person_tracks,
            labels=labels
        )

        if heatmap_img is not None:
            overlay = cv2.addWeighted(
                annotated_frame,
                0.6,
                heatmap_img,
                0.4,
                0
            )

            cv2.imwrite(
                os.path.join(cam_output_dir,
                             f"heatmap_{frame_count}.jpg"),
                heatmap_img
            )

            if report is not None:
                all_reports.append(report)

            out.write(overlay)
        else:
            out.write(annotated_frame)

        metrics.update(
            camera_id=cam_id,
            capture_time=capture_time
        )

        frame_count += 1

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    cap.release()
    out.release()
    metrics.stop()

    pipeline_wall_time = time.time() - pipeline_start_time

    final_metrics = metrics.save(
        os.path.join(cam_output_dir,
                     "baseline_metrics.json")
    )

    with open(
        os.path.join(cam_output_dir,
                     "zone_reports.json"),
        "w"
    ) as f:
        json.dump(all_reports, f, indent=4)

    avg_fps = frame_count / pipeline_wall_time if pipeline_wall_time > 0 else 0
    avg_det = sum(per_frame_detections) / len(per_frame_detections) if per_frame_detections else 0

    cam_summary = {
        "camera_id": cam_id,
        "video_path": video_path,
        "frames_processed": frame_count,
        "wall_time_sec": round(pipeline_wall_time, 3),
        "avg_fps": round(avg_fps, 2),
        "avg_persons_per_frame": round(avg_det, 2),
        "unique_persons_tracked": len(total_persons_seen),
        "heatmap_intervals_saved": len(all_reports),
    }

    print(f"{cam_id} complete.")
    print(f"  Frames processed   : {frame_count}")
    print(f"  Wall time          : {pipeline_wall_time:.2f}s")
    print(f"  Avg FPS            : {avg_fps:.2f}")
    print(f"  Unique persons     : {len(total_persons_seen)}")

    return cam_summary


# --------------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------------

if __name__ == "__main__":

    session_start = time.time()
    camera_summaries = []

    for cam_id, path in VIDEO_SOURCES.items():
        summary = process_camera(cam_id, path)
        if summary is not None:
            camera_summaries.append(summary)

    session_total_time = time.time() - session_start
    total_frames = sum(c["frames_processed"] for c in camera_summaries)
    total_persons = sum(c["unique_persons_tracked"] for c in camera_summaries)

    pipeline_summary = {
        "pipeline": "baseline",
        "session_wall_time_sec": round(session_total_time, 3),
        "cameras_processed": len(camera_summaries),
        "total_frames_processed": total_frames,
        "total_unique_persons": total_persons,
        "per_camera": camera_summaries,
    }

    summary_path = os.path.join(BASE_OUTPUT_DIR, "pipeline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(pipeline_summary, f, indent=4)

    print("\n=== Multi-camera processing finished ===")
    print(f"  Total session time : {session_total_time:.2f}s")
    print(f"  Total frames       : {total_frames}")
    print(f"  Total persons seen : {total_persons}")
    print(f"  Summary saved to   : {summary_path}")
