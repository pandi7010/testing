"""Camera sources for the conveyor timing tester.

Every source returns (frame_bgr, timestamp_s) from read(). The timestamp is in the time.time() clock
(for a video file it is the video's own time, so recorded runs measure correctly).

Sources:
  simulator  synthetic chain conveyor: blue rollers, one yellow roller per chain loop (no hardware needed)
  aravis     the HIFLY MV518UC industrial camera through Aravis (Linux, same as the CNN grader)
  opencv     any camera OpenCV can open (USB webcam / DirectShow on Windows) by index
  file       a recorded video file
"""
import math
import random
import time

import cv2
import numpy as np

SOURCES = ("simulator", "aravis", "opencv", "file")

# GenICam pixel format -> OpenCV conversion (same table as the CNN grader's camera_backends.py:
# OpenCV's Bayer names are shifted by one position, so BayerGB8 uses COLOR_BayerGR2BGR).
PIXEL_FORMATS = {
    "BayerGB8": ("bayer", cv2.COLOR_BayerGR2BGR),
    "BayerGR8": ("bayer", cv2.COLOR_BayerGB2BGR),
    "BayerRG8": ("bayer", cv2.COLOR_BayerBG2BGR),
    "BayerBG8": ("bayer", cv2.COLOR_BayerRG2BGR),
    "Mono8": ("mono", cv2.COLOR_GRAY2BGR),
    "RGB8": ("rgb", cv2.COLOR_RGB2BGR),
    "BGR8": ("bgr", None),
}


class CameraError(Exception):
    pass


def convert_to_bgr(data, width, height, pixel_format):
    if pixel_format not in PIXEL_FORMATS:
        raise CameraError(f"Pixel format {pixel_format} not supported ({', '.join(PIXEL_FORMATS)}).")
    kind, code = PIXEL_FORMATS[pixel_format]
    channels = 1 if kind in ("bayer", "mono") else 3
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size != width * height * channels:
        raise CameraError(f"Buffer is {arr.size} bytes, expected {width * height * channels}.")
    if channels == 1:
        return cv2.cvtColor(arr.reshape((height, width)), code)
    img = arr.reshape((height, width, 3))
    return img.copy() if code is None else cv2.cvtColor(img, code)


# ------------------------------------------------------------------------------------------ simulator
class SimulatorSource:
    """A chain conveyor seen from above, moving left -> right.

    The chain is a closed loop of `rollers` rollers; roller 0 is yellow, the rest are blue.
    One chain loop takes rollers * pitch_px / speed_px_s seconds. `wobble_pct` randomly varies the
    speed so the cycle-time log shows differences, like a slipping or uneven belt.
    """
    name = "simulator"

    def __init__(self, width=960, height=540, fps=60.0, rollers=24, pitch_px=70, speed_px_s=420.0,
                 wobble_pct=0.0, realtime=True, clock=None):
        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        self.rollers = max(2, int(rollers))
        self.pitch = float(pitch_px)
        self.speed = float(speed_px_s)
        self.wobble_pct = float(wobble_pct)
        self.realtime = realtime
        self.clock = clock or time.time
        self.pos = 0.0               # chain position in px
        self._speed_now = self.speed
        self._next_wobble = 0.0
        self._t = None
        self._background = self._draw_background()

    @property
    def nominal_cycle_s(self):
        return self.rollers * self.pitch / self.speed

    def open(self):
        self._t = self.clock()
        return {"source": "simulator", "size": f"{self.width} x {self.height}",
                "nominal cycle": f"{self.nominal_cycle_s:.3f} s"}

    def close(self):
        pass

    def _draw_background(self):
        bg = np.full((self.height, self.width, 3), (40, 40, 44), np.uint8)
        top, bottom = int(self.height * 0.18), int(self.height * 0.82)
        cv2.rectangle(bg, (0, top - 14), (self.width, top), (90, 90, 90), -1)          # chain rails
        cv2.rectangle(bg, (0, bottom), (self.width, bottom + 14), (90, 90, 90), -1)
        return bg

    def read(self):
        dt = 1.0 / self.fps
        if self.realtime:
            target = self._t + dt
            wait = target - self.clock()
            if wait > 0:
                time.sleep(wait)
            now = self.clock()
            step = now - self._t
            self._t = now
        else:
            self._t += dt
            now, step = self._t, dt
        if now >= self._next_wobble:
            spread = self.wobble_pct / 100.0
            self._speed_now = self.speed * (1.0 + random.uniform(-spread, spread))
            self._next_wobble = now + 0.5
        self.pos += self._speed_now * step
        return self._render(), now

    def _render(self):
        img = self._background.copy()
        top, bottom = int(self.height * 0.18), int(self.height * 0.82)
        radius = int(self.pitch * 0.32)
        first = math.floor((self.pos - self.width - self.pitch) / self.pitch)
        last = math.ceil(self.pos / self.pitch) + 1
        for k in range(first, last + 1):
            x = self.pos - k * self.pitch            # roller k entered at the left when pos == k*pitch
            if x < -self.pitch or x > self.width + self.pitch:
                continue
            index = k % self.rollers
            colour = (0, 215, 255) if index == 0 else (200, 110, 30)     # BGR: yellow / blue
            xi = int(round(x))
            cv2.rectangle(img, (xi - radius, top), (xi + radius, bottom), colour, -1)
            cv2.rectangle(img, (xi - radius // 3, top), (xi - radius // 6, bottom),
                          tuple(min(255, c + 50) for c in colour), -1)   # highlight
        noise = np.random.randint(0, 6, img.shape, np.uint8)
        return cv2.add(img, noise)


# ------------------------------------------------------------------------------------------ aravis
class AravisSource:
    name = "aravis"

    def __init__(self, device_id="", exposure_us=None, gain=None):
        self.device_id = device_id
        self.exposure_us = exposure_us
        self.gain = gain
        self.camera = self.stream = None
        self.pixel_format = ""

    def open(self):
        try:
            import gi
            gi.require_version("Aravis", "0.8")
            from gi.repository import Aravis
        except Exception as exc:
            raise CameraError(f"Aravis is not available on this computer ({exc}). "
                              "Use 'opencv' or 'file' on Windows.")
        self._Aravis = Aravis
        Aravis.update_device_list()
        ids = [Aravis.get_device_id(i) for i in range(Aravis.get_n_devices())]
        if not ids:
            raise CameraError("No Aravis camera found.")
        if self.device_id and self.device_id not in ids:
            raise CameraError(f"Camera {self.device_id} not found (found: {', '.join(ids)}).")
        try:
            self.camera = Aravis.Camera.new(self.device_id or ids[0])
        except Exception as exc:
            raise CameraError(f"Camera could not be opened (is the grader running?): {exc}")
        dev = self.camera.get_device()
        self.pixel_format = self.camera.get_pixel_format_as_string()
        if self.pixel_format not in PIXEL_FORMATS:
            raise CameraError(f"Pixel format {self.pixel_format} not supported.")
        if self.exposure_us:
            try:
                dev.set_string_feature_value("ExposureAuto", "Off")
                self.camera.set_exposure_time(float(self.exposure_us))
            except Exception:
                pass
        if self.gain is not None:
            try:
                dev.set_string_feature_value("GainAuto", "Off")
                self.camera.set_gain(float(self.gain))
            except Exception:
                pass
        self.stream = self.camera.create_stream(None, None)
        payload = self.camera.get_payload()
        for _ in range(10):
            self.stream.push_buffer(Aravis.Buffer.new_allocate(payload))
        self.camera.start_acquisition()
        try:
            _x, _y, w, h = self.camera.get_region()
            size = f"{w} x {h}"
        except Exception:
            size = "?"
        return {"source": "aravis", "camera": self.device_id or ids[0], "size": size,
                "pixel format": self.pixel_format}

    def read(self):
        Aravis = self._Aravis
        buf = self.stream.timeout_pop_buffer(2_000_000)
        if buf is None:
            raise CameraError("No frame from the camera for 2 s.")
        try:
            if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                return None, time.time()
            ts = time.time()
            frame = convert_to_bgr(buf.get_data(), buf.get_image_width(), buf.get_image_height(), self.pixel_format)
            return frame, ts
        finally:
            self.stream.push_buffer(buf)

    def close(self):
        try:
            if self.camera:
                self.camera.stop_acquisition()
        except Exception:
            pass
        self.camera = self.stream = None


# ------------------------------------------------------------------------------------------ opencv / file
class OpenCVSource:
    name = "opencv"

    def __init__(self, index=0, width=0, height=0):
        self.index = int(index)
        self.width, self.height = int(width or 0), int(height or 0)
        self.cap = None

    def open(self):
        import platform
        api = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(self.index, api)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise CameraError(f"OpenCV camera {self.index} could not be opened.")
        if self.width and self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return {"source": "opencv", "index": self.index, "size": f"{w} x {h}"}

    def read(self):
        ok, frame = self.cap.read()
        ts = time.time()
        if not ok:
            raise CameraError("OpenCV camera stopped sending frames.")
        return frame, ts

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = None


class FileSource:
    """Plays a video at its real speed; timestamps are the video's own time (so cycle times are true)."""
    name = "file"

    def __init__(self, path, loop=True):
        self.path = path
        self.loop = loop
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise CameraError(f"Video {self.path} could not be opened.")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._base = time.time()
        self._wall0 = time.time()
        self._offset = 0.0
        return {"source": "file", "path": self.path, "fps": f"{self.fps:.1f}"}

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            if not self.loop:
                raise CameraError("End of video.")
            self._offset += self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 + 1.0 / self.fps
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                raise CameraError("Video could not be read.")
        vt = self._offset + self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        wait = (self._wall0 + vt) - time.time()
        if wait > 0:
            time.sleep(wait)
        return frame, self._base + vt

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = None


def make_source(cfg):
    """cfg = the 'camera' section of config.json."""
    src = cfg.get("source", "simulator")
    if src == "simulator":
        s = cfg.get("simulator", {})
        return SimulatorSource(rollers=s.get("rollers", 24), pitch_px=s.get("pitch_px", 70),
                               speed_px_s=s.get("speed_px_s", 420.0), wobble_pct=s.get("wobble_pct", 1.0),
                               fps=s.get("fps", 60.0))
    if src == "aravis":
        return AravisSource(cfg.get("aravis_device_id", ""), cfg.get("exposure_us"), cfg.get("gain"))
    if src == "opencv":
        return OpenCVSource(cfg.get("opencv_index", 0), cfg.get("opencv_width", 0), cfg.get("opencv_height", 0))
    if src == "file":
        return FileSource(cfg.get("file_path", ""), True)
    raise CameraError(f"Unknown camera source {src}")
