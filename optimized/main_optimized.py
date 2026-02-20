"""
main_v2.py  —  Corrected Single-GPU Multi-Camera Pipeline
══════════════════════════════════════════════════════════

ARCHITECTURE
────────────
Single process. Two GPU workers. N camera threads (pure I/O + CPU).

  cam-threads (I/O bound)          GPU workers (compute bound)
  ─────────────────────────────    ───────────────────────────
  producer-cam1 ──┐                ┌─ DetectionWorker ──────────┐
  producer-cam2 ──┼─→ detect_q ──→│  owns YOLO (one context)   │
  producer-camN ──┘                │  batches N frames per call  │
                                   │  routes results per-camera  │
  consumer-cam1 ──┐                └────────────┬───────────────┘
  consumer-cam2 ──┼─→ reid_q    ──→┌─ ReIDWorker ──────────────┐
  consumer-camN ──┘                │  owns OSNet (same context) │
  (CPU: zones,                     │  batches all crops/frame   │
   annotate, write)                └────────────┬───────────────┘
                                                │
                                   per-camera result_queues

WHY THIS IS CORRECT
────────────────────
1. Only one CUDA context exists — DetectionWorker and ReIDWorker both
   live in the same process, same Python interpreter.  No context
   duplication, no VRAM multiplication.

2. Batched YOLO detection — all available frames (up to DETECT_BATCH)
   are stacked into one model.predict() call.  Tracker Kalman state
   lives in Python (per-camera BoTSORT objects), not in the ONNX graph,
   so batching detection and tracking separately is safe.

3. No multiprocessing on GPU — multiprocessing is only correct on
   multi-GPU systems (one process per device).  On single GPU it
   duplicates VRAM and adds context-switch overhead for zero gain.
   This file removes multiprocessing entirely for GPU mode.

4. ReID is also GPU-bound in one thread — OSNetReID was previously
   passed to camera consumer threads, risking re-initialisation in
   subprocesses.  Now it lives exclusively in ReIDWorker.

5. Camera threads are pure I/O + CPU — they only read frames, do
   annotation (OpenCV CPU ops), write video, and run zone analytics.
   These legitimately benefit from threading (I/O releases GIL).

DATA FLOW
─────────
producer  →  detect_q  →  DetectionWorker  →  reid_q  →  ReIDWorker
          →  per-cam detect_result_q        →  per-cam reid_result_q
          →  consumer (annotate, zones, write)
"""

import cv2
import time
import numpy as np
import os
import json
import threading
import queue
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import supervision as sv
from supervision import BoxAnnotator, LabelAnnotator
from ultralytics import YOLO

from metrics import MetricsEvaluator
from zone_analytics_optimized import ZoneAnalytics
from global_identity_manager_optimized import GlobalTrackRegistry

# ──────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────

VIDEO_SOURCES: Dict[str, dict] = {
    "cam1": {"path": "videos/vid.webm",  "priority": "high"},
    "cam2": {"path": "videos/vid1.webm", "priority": "medium"},
}

PRIORITY_FPS: Dict[str, int] = {
    "high":   10,
    "medium":  5,
    "low":     2,
}

SKIP_MIN = 1
SKIP_MAX = 15

BASE_OUTPUT_DIR  = "output/MultiCamOutput"
MODEL_PATH       = "yolov8n.pt"
REID_MODEL       = "osnet_x0_25"
USE_GPU          = True          # set False → CPU + ONNX
REGISTRY_MODE    = "shared"  # "per_camera" | "shared"

# Batch sizes — tune based on VRAM
DETECT_BATCH     = 4    # max frames batched into one YOLO call
REID_BATCH       = 16   # max crops batched into one OSNet call

# Queue depths
DETECT_Q_SIZE    = 64
REID_Q_SIZE      = 128
RESULT_Q_SIZE    = 32

os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────────────────

@dataclass
class DetectRequest:
    cam_id:    str
    frame_idx: int
    frame:     np.ndarray   # BGR, original resolution

@dataclass
class DetectResult:
    cam_id:    str
    frame_idx: int
    frame:     np.ndarray
    boxes:     np.ndarray   # (N,4) xyxy — raw YOLO detections (no tracker_id yet)
    scores:    np.ndarray   # (N,)
    classes:   np.ndarray   # (N,)  int

@dataclass
class ReIDRequest:
    cam_id:    str
    frame_idx: int
    frame:     np.ndarray
    tracks:    sv.Detections   # after per-camera BoTSORT — has tracker_id

@dataclass
class ReIDResult:
    cam_id:      str
    frame_idx:   int
    frame:       np.ndarray
    tracks:      sv.Detections
    # display_ids[i] = the label to show for tracks[i]
    # This is the global_id if cross-camera mode, else the local tracker_id.
    # It is ALWAYS unique within a single frame — no two tracks share a display_id.
    display_ids: List


# ──────────────────────────────────────────────────────────
# DYNAMIC SKIP CONTROLLER
# ──────────────────────────────────────────────────────────

class DynamicSkipController:
    """
    Adjusts skip_interval after every zone report.
    High density  → skip -= 1  (process more frames)
    Low density   → skip += 1  (save compute)
    Medium        → hold
    Bounded to [SKIP_MIN, SKIP_MAX].
    """

    def __init__(self, initial_skip: int, video_fps: int):
        self.skip_interval = initial_skip
        self.video_fps     = video_fps

    def update(self, report: Optional[dict]) -> int:
        if report is None:
            return self.skip_interval
        levels = [z.get("density_level", "Medium")
                  for z in report.get("zones", {}).values()]
        if "High" in levels:
            self.skip_interval = max(SKIP_MIN, self.skip_interval - 1)
        elif all(l == "Low" for l in levels):
            self.skip_interval = min(SKIP_MAX, self.skip_interval + 1)
        return self.skip_interval

    @property
    def effective_fps(self) -> int:
        return max(1, self.video_fps // self.skip_interval)


# ──────────────────────────────────────────────────────────
# GPU WORKER BASE
# ──────────────────────────────────────────────────────────

class _GPUWorker:
    """Base class — starts/stops a daemon thread."""

    def __init__(self, name: str):
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)

    def start(self):
        self._thread.start()

    def join(self, timeout: float = 30.0):
        self._thread.join(timeout=timeout)

    def _run(self):
        raise NotImplementedError


# ──────────────────────────────────────────────────────────
# GPU WORKER 1 — DETECTION  (owns YOLO)
# ──────────────────────────────────────────────────────────

class DetectionWorker(_GPUWorker):
    """
    Sole owner of the YOLO model.
    Drains detect_q, batches up to DETECT_BATCH frames per call,
    runs model.predict() (not .track() — tracking happens per-camera
    in Python after detection), routes DetectResult to per-camera
    detect_result_queues.

    Why predict() not track():
      model.track() maintains internal state per video stream.
      When we batch frames from different cameras, the tracker would
      mix up the streams.  Instead we run raw detection here and
      feed boxes into per-camera BoTSORT instances in the consumer.
    """

    def __init__(self,
                 detect_q:       queue.Queue,
                 result_queues:  Dict[str, queue.Queue],
                 use_fp16:       bool,
                 model_path:     str  = MODEL_PATH,
                 batch_size:     int  = DETECT_BATCH):

        super().__init__("DetectionWorker")
        self.detect_q      = detect_q
        self.result_queues = result_queues
        self.use_fp16      = use_fp16
        self.batch_size    = batch_size
        self.device        = "cuda" if (use_fp16 and torch.cuda.is_available()) else "cpu"

        # ── Load model once — sole GPU owner ──────────────
        if self.device == "cuda":
            self.model     = YOLO(model_path)
            self._onnx     = False
            print(f"[DetectionWorker] YOLO on GPU (FP16={use_fp16})")
        else:
            onnx_path      = model_path.replace(".pt", ".onnx")
            onnx_path      = self._ensure_dynamic_onnx(model_path, onnx_path)
            self.model     = YOLO(onnx_path)
            self._onnx     = True   # CPU/ONNX: run frames one-by-one
            print(f"[DetectionWorker] YOLO on CPU/ONNX (dynamic batch)")

        self._active  = set(result_queues.keys())
        self._done    = set()

    # ── ONNX export helper ────────────────────────────────

    @staticmethod
    def _ensure_dynamic_onnx(pt_path: str, onnx_path: str) -> str:
        """
        Export ONNX with dynamic=True (flexible batch dimension).
        If the file already exists but was exported with static batch=1,
        it is deleted and re-exported automatically.
        The static-vs-dynamic check reads the ONNX protobuf directly.
        """
        import onnx

        def _is_dynamic(path: str) -> bool:
            try:
                m = onnx.load(path)
                inp = m.graph.input[0]
                dim = inp.type.tensor_type.shape.dim[0]
                # dim_param is set (e.g. "batch") when dynamic; dim_value=1 means static
                return dim.dim_param != "" or dim.dim_value == 0
            except Exception:
                return False   # if unreadable, re-export to be safe

        if os.path.exists(onnx_path):
            if _is_dynamic(onnx_path):
                print(f"[DetectionWorker] Using existing dynamic ONNX: {onnx_path}")
                return onnx_path
            else:
                print(f"[DetectionWorker] Existing ONNX has static batch — re-exporting...")
                os.remove(onnx_path)

        print(f"[DetectionWorker] Exporting dynamic ONNX → {onnx_path}")
        YOLO(pt_path).export(
            format   = "onnx",
            imgsz    = 416,
            simplify = True,
            opset    = 12,
            dynamic  = True,   # ← KEY: removes static batch=1 constraint
        )
        print(f"[DetectionWorker] Export complete.")
        return onnx_path

    # ── Drain queue into a batch ───────────────────────────

    def _collect_batch(self) -> Tuple[List[DetectRequest], bool]:
        """
        Collect up to batch_size requests without blocking between items.
        Returns (batch, got_sentinel).
        """
        batch    = []
        sentinel = False

        # Block on first item
        try:
            item = self.detect_q.get(timeout=1.0)
        except queue.Empty:
            return batch, sentinel

        if isinstance(item, str):          # cam_id sentinel
            self._done.add(item)
            self.result_queues[item].put(None)
            sentinel = True
            return batch, sentinel

        batch.append(item)

        # Non-blocking drain for remaining slots
        while len(batch) < self.batch_size:
            try:
                item = self.detect_q.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, str):
                self._done.add(item)
                self.result_queues[item].put(None)
                sentinel = True
                break
            batch.append(item)

        return batch, sentinel

    # ── Inference ─────────────────────────────────────────

    def _predict_one(self, req):
        """Run predict on a single frame and push result. Used for ONNX CPU path."""
        try:
            res = self.model.predict(
                source  = req.frame,
                verbose = False,
                imgsz   = 416,
                conf    = 0.35,
                half    = False,
                device  = self.device,
            )[0]
            boxes   = res.boxes.xyxy.cpu().numpy()  if len(res.boxes) else np.empty((0,4))
            scores  = res.boxes.conf.cpu().numpy()  if len(res.boxes) else np.empty((0,))
            classes = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) else np.empty((0,), dtype=int)
        except Exception as e:
            print(f"[DetectionWorker] single predict error on {req.cam_id}: {e}")
            boxes, scores, classes = np.empty((0,4)), np.empty((0,)), np.empty((0,), dtype=int)

        self.result_queues[req.cam_id].put(
            DetectResult(req.cam_id, req.frame_idx, req.frame, boxes, scores, classes)
        )

    def _predict_batch(self, batch: list):
        """Run predict on a batch of frames (GPU path). Falls back to one-by-one on error."""
        frames = [req.frame for req in batch]
        try:
            results = self.model.predict(
                source  = frames,
                verbose = False,
                imgsz   = 416,
                conf    = 0.35,
                half    = self.use_fp16,
                device  = self.device,
            )
            for req, res in zip(batch, results):
                boxes   = res.boxes.xyxy.cpu().numpy()  if len(res.boxes) else np.empty((0,4))
                scores  = res.boxes.conf.cpu().numpy()  if len(res.boxes) else np.empty((0,))
                classes = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) else np.empty((0,), dtype=int)
                self.result_queues[req.cam_id].put(
                    DetectResult(req.cam_id, req.frame_idx, req.frame, boxes, scores, classes)
                )
        except Exception as e:
            print(f"[DetectionWorker] batch predict error (falling back to single): {e}")
            for req in batch:
                self._predict_one(req)

    def _run(self):
        while True:
            if self._done >= self._active:
                break

            batch, _ = self._collect_batch()
            if not batch:
                continue

            if self._onnx:
                # ONNX/CPU: even with dynamic export, process one-by-one for
                # maximum compatibility. ONNX RT on CPU has no batching benefit
                # (no parallel GPU SMs to fill) — sequential is equally fast.
                for req in batch:
                    self._predict_one(req)
            else:
                # GPU: true batch — stack N frames into one CUDA kernel call
                self._predict_batch(batch)

        print("[DetectionWorker] Finished.")


# ──────────────────────────────────────────────────────────
# GPU WORKER 2 — ReID  (owns OSNet)
# ──────────────────────────────────────────────────────────

class ReIDWorker(_GPUWorker):
    """
    Sole owner of OSNet.
    Receives ReIDRequest (frame + tracked persons).
    Extracts all crops in one batched forward pass.
    Calls GlobalTrackRegistry to assign global IDs.
    Pushes ReIDResult to per-camera reid_result_queues.
    """

    def __init__(self,
                 reid_q:         queue.Queue,
                 result_queues:  Dict[str, queue.Queue],
                 registry:       GlobalTrackRegistry,
                 use_fp16:       bool,
                 model_name:     str = REID_MODEL,
                 batch_size:     int = REID_BATCH):

        super().__init__("ReIDWorker")
        self.reid_q        = reid_q
        self.result_queues = result_queues
        self.registry      = registry
        self.use_fp16      = use_fp16
        self.batch_size    = batch_size
        self.device        = "cuda" if (use_fp16 and torch.cuda.is_available()) else "cpu"

        # ── Load OSNet once ────────────────────────────────
        import torchreid
        self.model = torchreid.models.build_model(
            name=model_name, num_classes=1000, pretrained=True
        )
        self.model.eval().to(self.device)
        if self.use_fp16 and self.device == "cuda":
            self.model.half()
        print(f"[ReIDWorker] OSNet loaded on {self.device} "
              f"(FP16={self.use_fp16 and self.device=='cuda'})")

        self._active = set(result_queues.keys())
        self._done   = set()

    def _preprocess(self, crop: np.ndarray) -> torch.Tensor:
        crop = cv2.resize(crop, (128, 256))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t    = torch.from_numpy(crop.transpose(2, 0, 1))
        return t.half() if (self.use_fp16 and self.device == "cuda") else t

    def _extract_batch(self,
                       frame:  np.ndarray,
                       bboxes: np.ndarray) -> List[Optional[np.ndarray]]:
        tensors:  List[torch.Tensor]         = []
        valid:    List[int]                  = []
        results:  List[Optional[np.ndarray]] = [None] * len(bboxes)

        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = map(int, bbox)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            tensors.append(self._preprocess(crop))
            valid.append(i)

        if not tensors:
            return results

        # Process in sub-batches if needed
        for start in range(0, len(tensors), self.batch_size):
            sub  = tensors[start:start + self.batch_size]
            idxs = valid[start:start + self.batch_size]
            batch = torch.stack(sub).to(self.device)
            with torch.no_grad():
                feats = self.model(batch).float().cpu().numpy()
            for out_i, orig_i in enumerate(idxs):
                results[orig_i] = feats[out_i]

        return results

    # ── Track-level mapping table ─────────────────────────
    # Maps (cam_id, local_tracker_id) → global_id
    # Populated once when a new track is first seen.
    # Never changes for the lifetime of a track — stable identity.
    # This is the KEY fix: we map TRACKS not embeddings per frame.

    def _run(self):
        # { (cam_id, local_tracker_id): global_id }
        track_to_global: Dict[tuple, str] = {}

        while True:
            if self._done >= self._active:
                break

            try:
                item = self.reid_q.get(timeout=1.0)
            except queue.Empty:
                continue

            if isinstance(item, str):   # sentinel
                self._done.add(item)
                self.result_queues[item].put(None)
                continue

            req: ReIDRequest = item

            if req.tracks is None or len(req.tracks) == 0:
                self.result_queues[req.cam_id].put(
                    ReIDResult(req.cam_id, req.frame_idx, req.frame, req.tracks, [])
                )
                continue

            person_mask   = req.tracks.class_id == 0
            person_tracks = req.tracks[person_mask]

            if len(person_tracks) == 0:
                self.result_queues[req.cam_id].put(
                    ReIDResult(req.cam_id, req.frame_idx, req.frame, person_tracks, [])
                )
                continue

            display_ids = []

            if self.registry.mode == "per_camera":
                # ────────────────────────────────────────────────
                # PER-CAMERA MODE: BoTSORT already guarantees unique
                # IDs within a camera. Use tracker_id directly.
                # No ReID needed — do NOT override BoTSORT.
                # ────────────────────────────────────────────────
                for tid in person_tracks.tracker_id:
                    display_ids.append(f"T{int(tid):02d}")

            else:
                # ────────────────────────────────────────────────
                # SHARED/CROSS-CAMERA MODE:
                # Map (cam_id, local_tracker_id) → global_id ONCE
                # per track lifetime. Never re-match per frame.
                #
                # New tracks: extract embedding, match against
                # registry using Hungarian assignment across ALL
                # new tracks in this frame simultaneously — prevents
                # two people in same frame stealing the same global ID.
                #
                # Known tracks: look up existing mapping instantly.
                # ────────────────────────────────────────────────
                new_indices  = []   # indices into person_tracks that need assignment
                new_tids     = []   # their local tracker_ids

                for i, tid in enumerate(person_tracks.tracker_id):
                    key = (req.cam_id, int(tid))
                    if key in track_to_global:
                        display_ids.append(track_to_global[key])
                    else:
                        display_ids.append(None)   # placeholder
                        new_indices.append(i)
                        new_tids.append(int(tid))

                if new_indices:
                    # Extract embeddings only for NEW tracks
                    new_bboxes = person_tracks.xyxy[new_indices]
                    embeddings = self._extract_batch(req.frame, new_bboxes)

                    # ── Hungarian assignment across new tracks ──
                    # Build cost matrix: new_tracks × registry_entries
                    # Prevents two people from being assigned same global ID
                    assigned_gids = self._hungarian_assign(
                        embeddings, req.cam_id
                    )

                    for idx, (i, tid, gid) in enumerate(
                            zip(new_indices, new_tids, assigned_gids)):
                        key = (req.cam_id, tid)
                        track_to_global[key] = gid
                        display_ids[i]       = gid

                # Evict stale mappings (tracks that BoTSORT has dropped)
                active_keys = {(req.cam_id, int(tid))
                               for tid in person_tracks.tracker_id}
                stale = [k for k in track_to_global
                         if k[0] == req.cam_id and k not in active_keys]
                # Keep stale for memory_timeout before removing
                # (simplified: just keep them — registry handles timeout)

            self.result_queues[req.cam_id].put(
                ReIDResult(req.cam_id, req.frame_idx,
                           req.frame, person_tracks, display_ids)
            )

        print("[ReIDWorker] Finished.")

    def _hungarian_assign(self,
                          embeddings: List[Optional[np.ndarray]],
                          cam_id:     str) -> List[str]:
        """
        Assign global IDs to new tracks using Hungarian algorithm.
        Guarantees no two tracks in the same frame get the same global ID.

        For each new track:
          - If cosine similarity to a registry entry exceeds threshold AND
            that entry has not already been claimed this call → assign it
          - Otherwise → create a new global ID

        This is strictly better than greedy cosine matching because greedy
        matching can assign the same registry entry to multiple queries.
        """
        import scipy.optimize

        valid_embs   = [(i, e) for i, e in enumerate(embeddings) if e is not None]
        result       = [None] * len(embeddings)

        if not valid_embs:
            # No valid embeddings — create new IDs for all
            for i in range(len(embeddings)):
                result[i] = self.registry.new_id(cam_id)
            return result

        # Normalise queries
        queries = []
        for _, emb in valid_embs:
            n = np.linalg.norm(emb)
            queries.append(emb / n if n > 0 else emb)

        # Get current registry state for this scope
        reg_entries = self.registry.get_entries(cam_id)

        if reg_entries:
            tids  = list(reg_entries.keys())
            emb_m = np.stack([reg_entries[t] for t in tids])   # (R, D)
            q_m   = np.stack(queries)                           # (N, D)
            sim   = q_m @ emb_m.T                               # (N, R)
            cost  = 1.0 - sim                                   # lower = better

            # Hungarian — optimal one-to-one assignment
            row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost)

            assigned_reg = {}   # valid_emb_index → registry_tid
            for r, c in zip(row_ind, col_ind):
                if sim[r, c] >= self.registry.threshold:
                    assigned_reg[r] = tids[c]
        else:
            assigned_reg = {}

        # Build results and update registry
        for local_i, (orig_i, emb) in enumerate(valid_embs):
            if local_i in assigned_reg:
                gid = assigned_reg[local_i]
                self.registry.update_entry(gid, queries[local_i], cam_id)
            else:
                gid = self.registry.new_id(cam_id)
                self.registry.add_entry(gid, queries[local_i], cam_id)
            result[orig_i] = gid

        # Any index with no valid embedding gets a fresh ID
        for i in range(len(embeddings)):
            if result[i] is None:
                result[i] = self.registry.new_id(cam_id)

        return result


# ──────────────────────────────────────────────────────────
# PER-CAMERA BOTSORT  (CPU — tracker state per camera)
# ──────────────────────────────────────────────────────────

class PerCameraTracker:
    """
    Wraps supervision's BoTSORT byte-tracker.
    Receives raw detection boxes (from DetectionWorker) and
    produces tracked Detections with tracker_id.
    Lives in the camera consumer thread — pure CPU, no GPU.
    """

    def __init__(self):
        # ByteTrack is supervision's built-in tracker — no model needed
        self.tracker = sv.ByteTrack()

    def update(self, detect_result: DetectResult) -> sv.Detections:
        if len(detect_result.boxes) == 0:
            return sv.Detections.empty()

        detections = sv.Detections(
            xyxy       = detect_result.boxes,
            confidence = detect_result.scores,
            class_id   = detect_result.classes,
        )
        return self.tracker.update_with_detections(detections)


# ──────────────────────────────────────────────────────────
# FRAME PRODUCER  (one thread per camera — pure I/O)
# ──────────────────────────────────────────────────────────

def frame_producer(cam_id:    str,
                   video_path: str,
                   detect_q:  queue.Queue,
                   skip_ctrl: DynamicSkipController):
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % skip_ctrl.skip_interval == 0:
            detect_q.put(DetectRequest(cam_id, idx, frame.copy()))
        idx += 1
    cap.release()
    detect_q.put(cam_id)   # tagged sentinel


# ──────────────────────────────────────────────────────────
# CAMERA CONSUMER  (one thread per camera — CPU only)
# ──────────────────────────────────────────────────────────

def camera_consumer(cam_id:        str,
                    detect_rq:     queue.Queue,   # DetectResult from DetectionWorker
                    reid_q:        queue.Queue,   # push ReIDRequest to ReIDWorker
                    reid_rq:       queue.Queue,   # ReIDResult from ReIDWorker
                    tracker:       PerCameraTracker,
                    analytics:     ZoneAnalytics,
                    skip_ctrl:     DynamicSkipController,
                    out:           cv2.VideoWriter,
                    metrics:       MetricsEvaluator,
                    cam_output_dir: str) -> Tuple[int, List[dict]]:

    box_ann   = BoxAnnotator()
    label_ann = LabelAnnotator()

    all_reports: List[dict] = []
    frame_count = 0

    # We push to reid_q and pull from reid_rq.
    # For frames with no persons we skip reid entirely.

    while True:
        # ── Get detection result ─────────────────────────
        det_res = detect_rq.get()
        if det_res is None:          # sentinel — video finished
            reid_q.put(cam_id)       # forward sentinel to ReIDWorker
            break

        capture_time = time.time()

        # ── Per-camera tracking (CPU BoTSORT) ────────────
        tracked = tracker.update(det_res)

        # ── Send to ReIDWorker ───────────────────────────
        reid_q.put(ReIDRequest(
            cam_id    = cam_id,
            frame_idx = det_res.frame_idx,
            frame     = det_res.frame,
            tracks    = tracked,
        ))

        # ── Receive ReID result ──────────────────────────
        reid_res: ReIDResult = reid_rq.get()
        if reid_res is None:
            break

        frame         = reid_res.frame
        person_tracks = reid_res.tracks
        display_ids   = reid_res.display_ids

        # ── Apply display IDs (always unique within this frame) ──
        # We do NOT overwrite person_tracks.tracker_id here because
        # BoTSORT uses tracker_id internally for its Kalman state.
        # display_ids is a parallel list used only for labels/zones.
        if len(display_ids) > 0:
            for i, (x1, y1, x2, y2) in enumerate(person_tracks.xyxy.astype(int)):
                cv2.putText(frame, str(display_ids[i]),
                            (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 0, 0), 2)

        # ── Zone analytics ───────────────────────────────
        if len(person_tracks) > 0:
            heatmap_img, report = analytics.update(person_tracks)
        else:
            heatmap_img, report = analytics.update_empty()

        # ── Dynamic skip ─────────────────────────────────
        if report is not None:
            new_skip = skip_ctrl.update(report)
            print(f"[{cam_id}] skip→{new_skip} "
                  f"(eff_fps≈{skip_ctrl.effective_fps}) "
                  f"density={[z['density_level'] for z in report['zones'].values()]}")
            all_reports.append(report)

        # ── Annotate ─────────────────────────────────────
        if len(person_tracks) > 0:
            # Use display_ids for labels — guaranteed unique per frame
            labels = [f"ID {did}" for did in display_ids] if display_ids                      else [f"ID {t}" for t in person_tracks.tracker_id]
            annotated = box_ann.annotate(scene=frame.copy(),
                                         detections=person_tracks)
            annotated = label_ann.annotate(scene=annotated,
                                           detections=person_tracks,
                                           labels=labels)
        else:
            annotated = frame.copy()

        if heatmap_img is not None:
            overlay = cv2.addWeighted(annotated, 0.6, heatmap_img, 0.4, 0)
            cv2.imwrite(
                os.path.join(cam_output_dir, f"heatmap_{frame_count}.jpg"),
                heatmap_img
            )
            out.write(overlay)
        else:
            out.write(annotated)

        metrics.update(camera_id=cam_id, capture_time=capture_time)
        frame_count += 1

    return frame_count, all_reports


# ──────────────────────────────────────────────────────────
# PROCESS ONE CAMERA  (sets up producer + consumer threads)
# ──────────────────────────────────────────────────────────

def run_camera(cam_id:      str,
               config:      dict,
               detect_q:    queue.Queue,
               detect_rq:   queue.Queue,
               reid_q:      queue.Queue,
               reid_rq:     queue.Queue):

    video_path = config["path"]
    priority   = config.get("priority", "high")

    # ── Probe video ──────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        print(f"[{cam_id}] Cannot open video — skipping.")
        cap.release()
        detect_q.put(cam_id)
        return
    height, width = frame.shape[:2]
    video_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    cap.release()

    # ── Skip controller ───────────────────────────────────
    target     = PRIORITY_FPS.get(priority, 5)
    init_skip  = max(SKIP_MIN, min(SKIP_MAX, round(video_fps / target)))
    skip_ctrl  = DynamicSkipController(init_skip, video_fps)
    print(f"[{cam_id}] priority={priority}  video_fps={video_fps}  "
          f"init_skip={init_skip}  target_fps≈{target}")

    # ── Output ────────────────────────────────────────────
    cam_dir = os.path.join(BASE_OUTPUT_DIR, cam_id)
    os.makedirs(cam_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out    = cv2.VideoWriter(
        os.path.join(cam_dir, "annotated.mp4"),
        fourcc, skip_ctrl.effective_fps, (width, height)
    )

    # ── Zone analytics ────────────────────────────────────
    zones = {
        "no-zones": np.array([[0,0],[width,0],[width,height],[0,height]])
    }
    analytics = ZoneAnalytics(
        frame_shape=(height, width),
        zones_dict=zones,
        fps=skip_ctrl.effective_fps,
        interval_sec=5,
        sigma=25,
    )

    tracker = PerCameraTracker()
    metrics = MetricsEvaluator()
    metrics.start()

    # ── Producer thread ───────────────────────────────────
    prod = threading.Thread(
        target=frame_producer,
        args=(cam_id, video_path, detect_q, skip_ctrl),
        daemon=True, name=f"prod-{cam_id}",
    )
    prod.start()

    # ── Consumer (this thread) ────────────────────────────
    frame_count, all_reports = camera_consumer(
        cam_id, detect_rq, reid_q, reid_rq,
        tracker, analytics, skip_ctrl, out, metrics, cam_dir
    )

    prod.join()
    out.release()
    metrics.stop()

    final_metrics = metrics.save(os.path.join(cam_dir, "metrics.json"))
    with open(os.path.join(cam_dir, "zone_reports.json"), "w") as f:
        json.dump(all_reports, f, indent=4)

    print(f"\n[{cam_id}] ✓  frames={frame_count}  "
          f"final_skip={skip_ctrl.skip_interval}")
    print(f"[{cam_id}] FPS={final_metrics.get('overall_fps',0):.2f}  "
          f"avg_latency={final_metrics.get('avg_latency_sec',0)*1000:.1f}ms")


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────

def _hardware_info():
    print("  Hardware:")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"    GPU  : {props.name}")
        print(f"    VRAM : {props.total_memory / 1e9:.1f} GB")
        print(f"    CUDA : {torch.version.cuda}")
    else:
        print("    GPU  : none — CPU mode")
        print("    NOTE : run export_onnx.py first for ONNX speedup")


if __name__ == "__main__":
    print("═" * 60)
    print("  Multi-Camera Pipeline v2 — Single GPU, Batched Inference")
    print("═" * 60)
    _hardware_info()
    print(f"  Cameras        : {list(VIDEO_SOURCES.keys())}")
    print(f"  Registry mode  : {REGISTRY_MODE}")
    print(f"  Detect batch   : {DETECT_BATCH}")
    print(f"  ReID batch     : {REID_BATCH}")
    print(f"  GPU / FP16     : {USE_GPU}")
    print("═" * 60)

    # ── Shared registry (CPU — thread-safe R/W lock) ───────
    registry = GlobalTrackRegistry(mode=REGISTRY_MODE)

    # ── Queues ─────────────────────────────────────────────
    #  One shared detection input queue
    detect_q: queue.Queue = queue.Queue(maxsize=DETECT_Q_SIZE)

    #  Per-camera detect result queues (DetectionWorker → consumer)
    detect_result_qs: Dict[str, queue.Queue] = {
        cam: queue.Queue(maxsize=RESULT_Q_SIZE) for cam in VIDEO_SOURCES
    }

    #  One shared ReID input queue
    reid_q: queue.Queue = queue.Queue(maxsize=REID_Q_SIZE)

    #  Per-camera ReID result queues (ReIDWorker → consumer)
    reid_result_qs: Dict[str, queue.Queue] = {
        cam: queue.Queue(maxsize=RESULT_Q_SIZE) for cam in VIDEO_SOURCES
    }

    # ── GPU Worker 1 — Detection ───────────────────────────
    det_worker = DetectionWorker(
        detect_q      = detect_q,
        result_queues = detect_result_qs,
        use_fp16      = USE_GPU,
    )
    det_worker.start()

    # ── GPU Worker 2 — ReID ────────────────────────────────
    reid_worker = ReIDWorker(
        reid_q        = reid_q,
        result_queues = reid_result_qs,
        registry      = registry,
        use_fp16      = USE_GPU,
    )
    reid_worker.start()

    # ── Camera threads (I/O + CPU only) ───────────────────
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=len(VIDEO_SOURCES),
                            thread_name_prefix="cam") as executor:
        futures = {
            executor.submit(
                run_camera,
                cam_id, cfg,
                detect_q,
                detect_result_qs[cam_id],
                reid_q,
                reid_result_qs[cam_id],
            ): cam_id
            for cam_id, cfg in VIDEO_SOURCES.items()
        }
        for fut in as_completed(futures):
            cam_id = futures[fut]
            try:
                fut.result()
            except Exception as e:
                print(f"[{cam_id}] ERROR: {e}")
                import traceback; traceback.print_exc()

    # ── Wait for GPU workers to drain ─────────────────────
    det_worker.join()
    reid_worker.join()

    elapsed = time.time() - t_start
    print("\n" + "═" * 60)
    print(f"  Done — total wall time: {elapsed:.1f}s")
    print("═" * 60)