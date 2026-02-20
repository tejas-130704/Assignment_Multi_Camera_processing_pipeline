import numpy as np
import cv2
import json
import math
from datetime import datetime


class ZoneAnalytics:
    def __init__(self, frame_shape, zones_dict, fps=30, interval_sec=5, sigma=25):
        """
        frame_shape: (height, width)
        zones_dict: { "zone1": np.array([...]), ... }
        fps: video FPS
        interval_sec: aggregation window in seconds
        sigma: Gaussian spread
        """
        self.height, self.width = frame_shape
        self.zones = zones_dict
        self.fps = fps
        self.interval_frames = fps * interval_sec
        self.sigma = sigma

        # Frame counter
        self.frame_count = 0

        # Per-zone occupancy accumulation (for averaging)
        self.zone_occupancy_sum = {z: 0 for z in self.zones}

        # Gaussian heatmap for entire frame
        self.heatmap = np.zeros((self.height, self.width), dtype=np.float32)

        # Precompute meshgrid for Gaussian computation
        self.X, self.Y = np.meshgrid(np.arange(self.width),
                                     np.arange(self.height))

    # --------------------------------------------------------

    # def _add_gaussian(self, cx, cy):
    #     """
    #     Add Gaussian blob centered at (cx, cy)
    #     """
    #     gaussian = np.exp(
    #         -((self.X - cx) ** 2 + (self.Y - cy) ** 2) /
    #         (2 * self.sigma ** 2)
    #     )
    #     self.heatmap += gaussian

    # That computes a full-frame Gaussian:
    # For each person.
    # For each frame.
    # For resolution 1920x1080:
    # 2 million pixels × N persons × frames


    #optimized
    def _add_gaussian(self, cx, cy):

        radius = int(3 * self.sigma)

        x_min = max(0, cx - radius)
        x_max = min(self.width, cx + radius)

        y_min = max(0, cy - radius)
        y_max = min(self.height, cy + radius)

        x_range = np.arange(x_min, x_max)
        y_range = np.arange(y_min, y_max)

        X, Y = np.meshgrid(x_range, y_range)

        gaussian = np.exp(
            -((X - cx) ** 2 + (Y - cy) ** 2) /
            (2 * self.sigma ** 2)
        )

        self.heatmap[y_min:y_max, x_min:x_max] += gaussian


    # --------------------------------------------------------

    def update(self, tracks):
        """
        Call this every frame.
        When 5-sec window completes, returns:
        (heatmap_image, zone_report_dict)
        Otherwise returns (None, None)
        """

        # Reset current occupancy per frame
        zone_current = {z: 0 for z in self.zones}
        zone_track_ids = {z: set() for z in self.zones}



        if len(tracks) > 0:
            for xyxy, mask, confidence, class_id, tracker_id, data in tracks:
                x1, y1, x2, y2 = map(int, xyxy)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # Add Gaussian to full-frame heatmap
                if 0 <= cx < self.width and 0 <= cy < self.height:
                    self._add_gaussian(cx, cy)

                # Check zone occupancy
                for zone_name, polygon in self.zones.items():
                    if cv2.pointPolygonTest(polygon, (cx, cy), False) >= 0:
                        zone_current[zone_name] += 1
                        zone_track_ids[zone_name].add(tracker_id)


        # Accumulate occupancy
        for z in self.zones:
            self.zone_occupancy_sum[z] += zone_current[z]

        self.frame_count += 1

        # --------------------------------------------------------
        # If 5-sec window complete
        # --------------------------------------------------------
        if self.frame_count >= self.interval_frames:

            # Compute average occupancy
            zone_report = {
                "timestamp": str(datetime.now()),
                "zones": {}
            }

            for z in self.zones:
                avg_occ = self.zone_occupancy_sum[z] / self.interval_frames

                # Average number of people inside zone z during the 5-second window.
                if avg_occ < 2:
                    level = "Low"
                elif avg_occ < 5:
                    level = "Medium"
                else:
                    level = "High"

                zone_report["zones"][z] = {
                    "occupancy_count": zone_current[z],
                    "density_level": level,
                    "alert_triggered": True if level == "High" else False,
                    "track_ids": list(zone_track_ids[z])
                }



            # Normalize heatmap
            heatmap_norm = cv2.normalize(
                self.heatmap, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)

            heatmap_color = cv2.applyColorMap(
                heatmap_norm,
                cv2.COLORMAP_JET
            )

            # Reset for next window
            self.heatmap.fill(0)
            self.zone_occupancy_sum = {z: 0 for z in self.zones}
            self.frame_count = 0

            return heatmap_color, zone_report

        return None, None
