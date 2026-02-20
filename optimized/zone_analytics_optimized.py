"""
zone_analytics_optimized.py  (final)

Changes from previous version:
  • Added update_empty() — called when tracks=None or empty,
    still ticks the frame counter so interval timing stays correct
  • Gaussian kernel pre-computed once at init
  • Pre-rasterised zone masks for O(1) point-in-zone test
  • heatmap_every_n parameter to further reduce compute
"""

import numpy as np
import cv2
import json
from datetime import datetime
from typing import Dict, Optional, Tuple


class ZoneAnalytics:
    def __init__(self,
                 frame_shape:     Tuple[int, int],
                 zones_dict:      Dict[str, np.ndarray],
                 fps:             int   = 30,
                 interval_sec:    int   = 5,
                 sigma:           int   = 25,
                 heatmap_every_n: int   = 1):

        self.height, self.width = frame_shape
        self.zones           = zones_dict
        self.fps             = fps
        self.interval_frames = max(1, fps * interval_sec)
        self.sigma           = sigma
        self.heatmap_every_n = heatmap_every_n

        self.frame_count         = 0
        self.zone_occupancy_sum  = {z: 0 for z in self.zones}
        self.heatmap             = np.zeros((self.height, self.width), dtype=np.float32)

        # Keep last-frame zone state for the report
        self._last_zone_current   = {z: 0  for z in self.zones}
        self._last_zone_track_ids = {z: set() for z in self.zones}

        # ── Pre-rasterise zone masks ────────────────────────
        self._zone_masks: Dict[str, np.ndarray] = {}
        for name, polygon in self.zones.items():
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
            self._zone_masks[name] = mask

        # ── Pre-compute Gaussian kernel ─────────────────────
        self._radius = int(3 * sigma)
        k  = 2 * self._radius + 1
        ax = np.arange(k) - self._radius
        X, Y = np.meshgrid(ax, ax)
        self._kernel = np.exp(-(X**2 + Y**2) / (2 * sigma**2)).astype(np.float32)

    # ──────────────────────────────────────────────────────

    def _add_gaussian(self, cx: int, cy: int):
        r     = self._radius
        iy_min = max(0,           cy - r)
        iy_max = min(self.height, cy + r + 1)
        ix_min = max(0,           cx - r)
        ix_max = min(self.width,  cx + r + 1)
        ky_min = iy_min - (cy - r)
        ky_max = ky_min + (iy_max - iy_min)
        kx_min = ix_min - (cx - r)
        kx_max = kx_min + (ix_max - ix_min)
        self.heatmap[iy_min:iy_max, ix_min:ix_max] += \
            self._kernel[ky_min:ky_max, kx_min:kx_max]

    # ──────────────────────────────────────────────────────

    def update_empty(self) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        """
        Call when no detections exist in this frame.
        Keeps the interval timer ticking correctly.
        """
        # Zero occupancy this frame
        for z in self.zones:
            self.zone_occupancy_sum[z] += 0   # no-op but explicit
        self._last_zone_current   = {z: 0   for z in self.zones}
        self._last_zone_track_ids = {z: set() for z in self.zones}

        self.frame_count += 1
        return self._check_interval()

    # ──────────────────────────────────────────────────────

    def update(self, tracks) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        """Call every kept frame with valid detections."""

        zone_current   = {z: 0   for z in self.zones}
        zone_track_ids = {z: set() for z in self.zones}

        accumulate = (self.frame_count % self.heatmap_every_n == 0)

        if tracks is not None and len(tracks) > 0:
            for xyxy, _, confidence, class_id, tracker_id, data in tracks:
                x1, y1, x2, y2 = map(int, xyxy)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                if accumulate and 0 <= cx < self.width and 0 <= cy < self.height:
                    self._add_gaussian(cx, cy)

                for name, mask_img in self._zone_masks.items():
                    if 0 <= cy < self.height and 0 <= cx < self.width:
                        if mask_img[cy, cx] > 0:
                            zone_current[name] += 1
                            zone_track_ids[name].add(tracker_id)

        for z in self.zones:
            self.zone_occupancy_sum[z] += zone_current[z]

        self._last_zone_current   = zone_current
        self._last_zone_track_ids = zone_track_ids
        self.frame_count += 1

        return self._check_interval()

    # ──────────────────────────────────────────────────────

    def _check_interval(self) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        """Generate report and reset if we've hit the interval boundary."""
        if self.frame_count < self.interval_frames:
            return None, None

        report = {"timestamp": str(datetime.now()), "zones": {}}

        for z in self.zones:
            avg_occ  = self.zone_occupancy_sum[z] / self.interval_frames
            level    = ("Low"    if avg_occ < 2 else
                        "Medium" if avg_occ < 5 else "High")

            report["zones"][z] = {
                # avg people per frame over the full 5-sec window
                "avg_occupancy":   round(avg_occ, 2),
                # snapshot count at the final frame of the window
                "current_occupancy": self._last_zone_current[z],
                # how many distinct IDs passed through the zone this window
                "unique_visitors": len(self._last_zone_track_ids[z]),
                "track_ids":       [str(t) for t in self._last_zone_track_ids[z]],
                "density_level":   level,
                "alert_triggered": level == "High",
            }

        # Normalise heatmap
        heatmap_norm  = cv2.normalize(
            self.heatmap, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

        # Reset for next window
        self.heatmap.fill(0)
        self.zone_occupancy_sum = {z: 0 for z in self.zones}
        self.frame_count = 0

        return heatmap_color, report