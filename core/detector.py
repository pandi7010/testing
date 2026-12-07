"""Yellow-roller detection on the decision line.

The decision line is two points in normalised image coordinates (0..1), so it survives a change of
camera resolution. A band of `band_px` pixels around the line is the only area looked at. Inside the
band the yellow pixels (HSV range) are counted; when their share rises above `on_pct` the yellow
roller is TOUCHING the line (one hit). It must fall below `off_pct` and `holdoff_ms` must have passed
before the next hit can count, so one roller passage = exactly one hit.
Blue rollers are counted too, only for display.
"""
from dataclasses import dataclass, asdict, field

import cv2
import numpy as np

PROCESS_WIDTH = 640          # frames are scaled to this width for detection (speed); band_px is in these pixels


@dataclass
class DetectorSettings:
    line: list = field(default_factory=lambda: [[0.5, 0.1], [0.5, 0.9]])   # [[x1, y1], [x2, y2]] normalised
    band_px: int = 6
    h_low: int = 18           # OpenCV hue 0..179; yellow is about 20..35
    h_high: int = 38
    s_min: int = 90
    v_min: int = 90
    on_pct: float = 10.0      # yellow share of the band (%) that counts as touching
    off_pct: float = 3.0      # share below which the roller has left the line
    holdoff_ms: int = 500     # minimum time between two hits

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s

    def to_dict(self):
        return asdict(self)


@dataclass
class DetectionResult:
    yellow_pct: float
    blue_pct: float
    touching: bool
    hit: bool                 # True only on the frame where a new touch starts
    timestamp: float
    mask: object = None       # yellow mask inside the band (processing size), for display


class LineDetector:
    def __init__(self, settings: DetectorSettings):
        self.settings = settings
        self._band_key = None
        self._band = None
        self._band_count = 1
        self.touching = False
        self.last_hit_t = None

    def reset(self):
        self.touching = False
        self.last_hit_t = None

    def _band_mask(self, h, w):
        s = self.settings
        key = (h, w, tuple(map(tuple, s.line)), int(s.band_px))
        if key != self._band_key:
            mask = np.zeros((h, w), np.uint8)
            (x1, y1), (x2, y2) = s.line
            p1 = (int(round(x1 * (w - 1))), int(round(y1 * (h - 1))))
            p2 = (int(round(x2 * (w - 1))), int(round(y2 * (h - 1))))
            cv2.line(mask, p1, p2, 255, max(1, int(s.band_px)))
            self._band, self._band_key = mask, key
            self._band_count = max(1, int(cv2.countNonZero(mask)))
        return self._band

    @staticmethod
    def scale_for(frame):
        h, w = frame.shape[:2]
        if w <= PROCESS_WIDTH:
            return frame
        return cv2.resize(frame, (PROCESS_WIDTH, int(round(h * PROCESS_WIDTH / w))), interpolation=cv2.INTER_AREA)

    def process(self, frame_bgr, timestamp, want_mask=False):
        s = self.settings
        small = self.scale_for(frame_bgr)
        h, w = small.shape[:2]
        band = self._band_mask(h, w)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lo, hi = int(s.h_low), int(s.h_high)
        if lo <= hi:
            yellow = cv2.inRange(hsv, (lo, int(s.s_min), int(s.v_min)), (hi, 255, 255))
        else:                                    # wrap-around hue range
            yellow = cv2.inRange(hsv, (lo, int(s.s_min), int(s.v_min)), (179, 255, 255)) | \
                     cv2.inRange(hsv, (0, int(s.s_min), int(s.v_min)), (hi, 255, 255))
        blue = cv2.inRange(hsv, (95, 80, 60), (130, 255, 255))
        yellow &= band
        blue &= band
        ypct = 100.0 * cv2.countNonZero(yellow) / self._band_count
        bpct = 100.0 * cv2.countNonZero(blue) / self._band_count

        hit = False
        if self.touching:
            if ypct < float(s.off_pct):
                self.touching = False
        elif ypct >= float(s.on_pct):
            if self.last_hit_t is None or (timestamp - self.last_hit_t) * 1000.0 >= float(s.holdoff_ms):
                hit = True
                self.last_hit_t = timestamp
            self.touching = True
        return DetectionResult(ypct, bpct, self.touching, hit, timestamp, yellow if want_mask else None)


def sample_hue(frame_bgr, x_norm, y_norm, radius=4):
    """Median HSV around a clicked point (normalised coords) -> (h, s, v). Used by 'pick yellow colour'."""
    h, w = frame_bgr.shape[:2]
    x, y = int(x_norm * (w - 1)), int(y_norm * (h - 1))
    patch = frame_bgr[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return tuple(int(v) for v in np.median(hsv, axis=0))
