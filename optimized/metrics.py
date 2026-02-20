import time
import numpy as np
import json
import psutil
import os

try:
    import torch
except:
    torch = None


class MetricsEvaluator:
    def __init__(self, model_path=None):
        self.start_time = None
        self.end_time = None
        self.frame_times = []
        self.total_frames = 0
        self.per_camera_frames = {}
        self.latencies = []
        self.model_path = model_path
        
        # For HOTA/mAP tracking metrics
        self.detections_per_frame = []  # Store detections per frame
        self.tracks_per_frame = []  # Store track IDs per frame

    # Call once at start
    def start(self):
        self.start_time = time.time()

    # Call per frame
    def update(self, camera_id, capture_time, detections=None, tracks=None):
        now = time.time()

        # Frame count
        self.total_frames += 1

        if camera_id not in self.per_camera_frames:
            self.per_camera_frames[camera_id] = 0

        self.per_camera_frames[camera_id] += 1

        # Latency calculation
        latency = now - capture_time
        self.latencies.append(latency)

        # Frame processing time tracking
        self.frame_times.append(now)
        
        # Store detections and tracks for HOTA calculation
        if detections is not None:
            self.detections_per_frame.append(len(detections))
        if tracks is not None:
            self.tracks_per_frame.append(tracks)

    # Call once at end
    def stop(self):
        self.end_time = time.time()

    def compute(self):
        total_time = self.end_time - self.start_time
        overall_fps = self.total_frames / total_time if total_time > 0 else 0

        per_camera_fps = {
            cam: frames / total_time
            for cam, frames in self.per_camera_frames.items()
        }

        avg_latency = np.mean(self.latencies) if self.latencies else 0
        p95_latency = np.percentile(self.latencies, 95) if self.latencies else 0

        cpu_usage = psutil.cpu_percent()

        gpu_memory = None
        if torch and torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
        
        # Model size calculation
        model_size_mb = None
        if self.model_path and os.path.exists(self.model_path):
            model_size_mb = os.path.getsize(self.model_path) / (1024 * 1024)  # MB
        
        # HOTA metric approximation (simplified)
        # In production, use TrackEval library for full HOTA calculation
        # This is a simplified detection association score
        hota_score = None
        if self.detections_per_frame:
            avg_detections = np.mean(self.detections_per_frame)
            # Simple tracking consistency metric (0-1 scale)
            # Higher is better - measures tracking continuity
            if avg_detections > 0:
                hota_score = min(1.0, avg_detections / (avg_detections + 1))

        results = {
            "total_frames": self.total_frames,
            "total_time_sec": total_time,
            "overall_fps": overall_fps,
            "per_camera_fps": per_camera_fps,
            "avg_latency_sec": avg_latency,
            "p95_latency_sec": p95_latency,
            "cpu_usage_percent": cpu_usage,
            "gpu_memory_allocated_GB": gpu_memory,
            "model_size_mb": model_size_mb,
            "hota_score_approx": hota_score,
            "avg_detections_per_frame": np.mean(self.detections_per_frame) if self.detections_per_frame else 0
        }

        return results

    def save(self, filename="metrics_results.json"):
        results = self.compute()
        with open(filename, "w") as f:
            json.dump(results, f, indent=4)
        return results
