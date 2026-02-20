"""
global_identity_manager_v3.py — Corrected Registry

Key changes from previous version:
──────────────────────────────────────────────────────────────────
1. Exposes get_entries(), add_entry(), update_entry(), new_id()
   so ReIDWorker can perform Hungarian assignment externally.
   The previous get_track_id() did greedy per-embedding matching
   which allowed duplicate global IDs in the same frame.

2. mode="per_camera" registry is now truly passive — it just
   stores track→embedding for potential future cross-cam use,
   but ReIDWorker uses local tracker_ids directly as display IDs
   without consulting the registry at all.

3. mode="shared" registry supports the full Hungarian pipeline
   via the new public API.

4. R/W lock retained — simultaneous reads from N camera threads
   are non-blocking, writes are exclusive.
"""

import numpy as np
import time
import threading
from typing import Dict, Optional, Tuple


class _RWLock:
    def __init__(self):
        self._cond    = threading.Condition(threading.Lock())
        self._readers = 0

    def acquire_read(self):
        with self._cond:
            self._readers += 1

    def release_read(self):
        with self._cond:
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    def acquire_write(self):
        self._cond.acquire()
        while self._readers > 0:
            self._cond.wait()

    def release_write(self):
        self._cond.release()


class GlobalTrackRegistry:
    """
    Stores global track embeddings for cross-camera identity.

    Public API used by ReIDWorker._hungarian_assign():
        get_entries(cam_id)              → { global_id: embedding }
        add_entry(gid, embedding, cam_id)
        update_entry(gid, embedding, cam_id)
        new_id(cam_id)                   → fresh global_id string

    mode="per_camera"  — registry is inert; ReIDWorker uses
                         local BoTSORT tracker_ids directly.
    mode="shared"      — registry holds cross-camera embeddings;
                         ReIDWorker does Hungarian assignment.
    """

    def __init__(self,
                 similarity_threshold: float = 0.70,
                 memory_timeout:       float = 60.0,
                 ema_alpha:            float = 0.7,
                 mode:                 str   = "per_camera"):

        assert mode in ("per_camera", "shared")
        self.threshold = similarity_threshold
        self.timeout   = memory_timeout
        self.ema_alpha = ema_alpha
        self.mode      = mode

        # { global_id: {"embedding": np.ndarray, "last_seen": float} }
        self._registry: Dict[str, dict] = {}
        self._next_id  = 1
        self._lock     = _RWLock()

    # ── Public API ────────────────────────────────────────

    def get_entries(self, cam_id: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Return { global_id: unit_embedding } for all live entries.
        Cleans up stale entries as a side effect.
        Thread-safe read.
        """
        now = time.time()
        self._lock.acquire_read()
        try:
            live = {gid: d["embedding"]
                    for gid, d in self._registry.items()
                    if now - d["last_seen"] < self.timeout}
        finally:
            self._lock.release_read()
        return live

    def add_entry(self,
                  global_id: str,
                  unit_emb:  np.ndarray,
                  cam_id:    Optional[str] = None):
        """Register a new global_id with its embedding."""
        self._lock.acquire_write()
        try:
            self._registry[global_id] = {
                "embedding": unit_emb,
                "last_seen": time.time(),
            }
        finally:
            self._lock.release_write()

    def update_entry(self,
                     global_id: str,
                     unit_emb:  np.ndarray,
                     cam_id:    Optional[str] = None):
        """EMA-update an existing entry's embedding and refresh timestamp."""
        self._lock.acquire_write()
        try:
            if global_id in self._registry:
                old = self._registry[global_id]["embedding"]
                new = self.ema_alpha * unit_emb + (1 - self.ema_alpha) * old
                n   = np.linalg.norm(new)
                self._registry[global_id]["embedding"]  = new / n if n > 0 else new
                self._registry[global_id]["last_seen"]  = time.time()
        finally:
            self._lock.release_write()

    def new_id(self, cam_id: Optional[str] = None) -> str:
        """Allocate a fresh global ID (thread-safe)."""
        self._lock.acquire_write()
        try:
            gid = f"G{self._next_id:03d}"
            self._next_id += 1
        finally:
            self._lock.release_write()
        return gid

    def cleanup(self):
        """Evict timed-out entries. Call periodically if needed."""
        now = time.time()
        self._lock.acquire_write()
        try:
            stale = [gid for gid, d in self._registry.items()
                     if now - d["last_seen"] >= self.timeout]
            for gid in stale:
                del self._registry[gid]
        finally:
            self._lock.release_write()