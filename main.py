"""21 Grade Cashew Sorting - Conveyor Timing Tester.

Camera view + decision line. Every time the yellow roller of the chain conveyor touches the decision
line, the time is logged; the time between two touches is one complete chain cycle, so the log shows
whether the conveyor timing differs. The touch also drives the PLC logic (output coil -> 0 / 24 V),
shown in the voltage panel.

Run:  python main.py
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

from core.camera import SOURCES, CameraError, make_source          # noqa: E402
from core.detector import DetectorSettings, LineDetector, sample_hue  # noqa: E402
from core.cycle_log import CycleLog                                  # noqa: E402
from core.plc import PLCLink, EJECTOR_COILS                          # noqa: E402

CONFIG_PATH = os.path.join(APP_DIR, "config.json")
LOG_DIR = os.path.join(APP_DIR, "logs")

# Theme (same colours as the CNN grader's ui_theme.py)
BG, PANEL, BORDER, TEXT, MUTED = "#0E1420", "#161E2E", "#263044", "#E6EAF2", "#8A94A8"
ACCENT, GOOD, WARN, BAD, IDLE = "#22B8CF", "#2FBF71", "#F2A93B", "#E5484D", "#3A4558"
FIELD = "#0B111B"
YELLOW = "#FFD21F"

DEFAULT_CONFIG = {
    "camera": {
        "source": "simulator",
        "simulator": {"rollers": 24, "pitch_px": 70, "speed_px_s": 420.0, "wobble_pct": 1.0, "fps": 60.0},
        "aravis_device_id": "", "exposure_us": None, "gain": None,
        "opencv_index": 0, "opencv_width": 0, "opencv_height": 0,
        "file_path": "",
    },
    "detector": DetectorSettings().to_dict(),
    "cycle": {"tolerance_pct": 2.0, "average_n": 10, "nominal_s": 0.0},
    "plc": {
        "mode": "simulator", "ip": "192.168.1.88", "port": 502, "unit_id": 1,
        "output_coil": "", "output_enabled": False, "output_mode": "pulse", "pulse_ms": 200, "high_v": 24.0,
        "analog": {"enabled": False, "address": 0, "kind": "holding", "raw_min": 0, "raw_max": 32000,
                   "v_min": 0.0, "v_max": 10.0},
    },
}


def merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config():
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return merge(DEFAULT_CONFIG, json.load(f))
    except (OSError, ValueError):
        return json.loads(json.dumps(DEFAULT_CONFIG))


# ======================================================================================= capture worker
class CaptureWorker:
    """Reads frames, runs the line detector on EVERY frame (timing accuracy) and reports hits."""

    def __init__(self, cam_cfg, detector, plc, events):
        self.cam_cfg = cam_cfg
        self.detector = detector
        self.plc = plc
        self.events = events
        self.want_mask = False
        self.latest = None               # (frame, result)
        self.fps = 0.0
        self.info = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)

    def get_latest(self):
        with self._lock:
            return self.latest

    def _run(self):
        source = None
        while not self._stop.is_set():
            try:
                source = make_source(self.cam_cfg)
                self.info = source.open()
                self.events.put(("status", f"Camera running: {self.info}"))
                self.detector.reset()
                times = []
                while not self._stop.is_set():
                    frame, ts = source.read()
                    if frame is None:
                        continue
                    res = self.detector.process(frame, ts, want_mask=self.want_mask)
                    self.plc.on_touch_state(res.touching)
                    if res.hit:
                        self.plc.on_hit()
                        self.events.put(("hit", ts))
                    times.append(ts)
                    if len(times) > 30:
                        times.pop(0)
                    if len(times) > 1 and times[-1] > times[0]:
                        self.fps = (len(times) - 1) / (times[-1] - times[0])
                    with self._lock:
                        self.latest = (frame, res)
            except CameraError as exc:
                self.events.put(("error", str(exc)))
            except Exception as exc:                       # keep the app alive, retry
                self.events.put(("error", f"Camera error: {exc!r}"))
            finally:
                if source is not None:
                    try:
                        source.close()
                    except Exception:
                        pass
                    source = None
            self._stop.wait(2.0)                           # retry after 2 s


# ======================================================================================= app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("21 Grade Cashew Sorting - Conveyor Timing Tester")
        self.configure(bg=BG)
        self.geometry("1500x900")
        self.minsize(1200, 760)
        self.cfg = load_config()
        self.events = queue.Queue()
        self.det_settings = DetectorSettings.from_dict(self.cfg["detector"])
        self.detector = LineDetector(self.det_settings)
        c = self.cfg["cycle"]
        self.cycle_log = CycleLog(LOG_DIR, c["tolerance_pct"], c["average_n"], c["nominal_s"])
        self.plc = PLCLink(self.cfg["plc"], log=lambda m: self.events.put(("status", m)))
        self.worker = None
        self.hit_marks = []               # hit timestamps for the voltage scope
        self._photo = None
        self._view = None                 # (x0, y0, scale, w, h) of the drawn frame on the canvas
        self._drag = None                 # endpoint index being dragged, or 'new'
        self._last_frame = None

        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(30, self._tick_view)
        self.after(100, self._tick_scope)
        self.after(50, self._tick_events)
        if self.cfg["plc"]["mode"] == "simulator":
            self.plc.connect()
        self.start_camera()

    # ------------------------------------------------------------------ look
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=PANEL, foreground=TEXT, fieldbackground=FIELD, bordercolor=BORDER,
                    lightcolor=PANEL, darkcolor=PANEL, troughcolor=FIELD, font=("Segoe UI", 10))
        s.configure("TFrame", background=PANEL)
        s.configure("Bg.TFrame", background=BG)
        s.configure("TLabel", background=PANEL, foreground=TEXT)
        s.configure("Muted.TLabel", foreground=MUTED)
        s.configure("Title.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 15, "bold"))
        s.configure("Head.TLabel", font=("Segoe UI", 11, "bold"), foreground=ACCENT)
        s.configure("Stat.TLabel", font=("Consolas", 11))
        s.configure("TLabelframe", background=PANEL, bordercolor=BORDER)
        s.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT, font=("Segoe UI", 10, "bold"))
        s.configure("TButton", background=IDLE, foreground=TEXT, padding=(10, 5))
        s.map("TButton", background=[("active", ACCENT)])
        s.configure("Go.TButton", background=GOOD)
        s.configure("Stop.TButton", background=BAD)
        s.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=IDLE, foreground=TEXT, padding=(14, 6))
        s.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", "#000000")])
        s.configure("Treeview", background=FIELD, fieldbackground=FIELD, foreground=TEXT, rowheight=24,
                    font=("Consolas", 10))
        s.configure("Treeview.Heading", background=IDLE, foreground=TEXT, font=("Segoe UI", 10, "bold"))
        s.configure("TEntry", fieldbackground=FIELD, foreground=TEXT, insertcolor=TEXT)
        s.configure("TCombobox", fieldbackground=FIELD, foreground=TEXT, arrowcolor=TEXT)
        s.configure("Horizontal.TScale", background=PANEL)
        self.option_add("*TCombobox*Listbox.background", FIELD)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)

    # ------------------------------------------------------------------ layout
    def _build(self):
        top = ttk.Frame(self, style="Bg.TFrame")
        top.pack(fill="x", padx=10, pady=(8, 4))
        ttk.Label(top, text="21 GRADE CASHEW  |  CONVEYOR TIMING TESTER", style="Title.TLabel").pack(side="left")
        self.btn_cam = ttk.Button(top, text="Stop camera", style="Stop.TButton", command=self.toggle_camera)
        self.btn_cam.pack(side="right", padx=4)
        self.lbl_status = ttk.Label(top, text="", style="Muted.TLabel", background=BG)
        self.lbl_status.pack(side="right", padx=12)

        body = ttk.Frame(self, style="Bg.TFrame")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body, style="Bg.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        # status strip over the camera
        strip = ttk.Frame(left)
        strip.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.led = tk.Canvas(strip, width=22, height=22, bg=PANEL, highlightthickness=0)
        self.led.pack(side="left", padx=(8, 4), pady=4)
        self.led_item = self.led.create_oval(3, 3, 19, 19, fill=IDLE, outline="")
        self.lbl_touch = ttk.Label(strip, text="Waiting for yellow roller", font=("Segoe UI", 11, "bold"))
        self.lbl_touch.pack(side="left")
        self.lbl_fps = ttk.Label(strip, text="", style="Stat.TLabel")
        self.lbl_fps.pack(side="right", padx=8)
        self.lbl_pct = ttk.Label(strip, text="", style="Stat.TLabel")
        self.lbl_pct.pack(side="right", padx=8)

        self.canvas = tk.Canvas(left, bg="#000000", highlightthickness=1, highlightbackground=BORDER)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Button-3>", self.on_pick_colour)
        ttk.Label(left, style="Muted.TLabel", background=BG,
                  text="Drag the line ends to move the decision line  |  Shift+drag = draw a new line  |  "
                       "Right-click a yellow roller = learn its colour").grid(row=2, column=0, sticky="w", pady=2)

        self._build_voltage(left).grid(row=3, column=0, sticky="ew", pady=(6, 0))

        nb = ttk.Notebook(body)
        nb.grid(row=0, column=1, sticky="nsew")
        nb.add(self._build_log_tab(nb), text="Cycle Log")
        nb.add(self._build_detect_tab(nb), text="Decision Line")
        nb.add(self._build_plc_tab(nb), text="PLC / Voltage")
        nb.add(self._build_camera_tab(nb), text="Camera")

    # ---- voltage panel (always visible)
    def _build_voltage(self, parent):
        f = ttk.LabelFrame(parent, text="PLC OUTPUT VOLTAGE")
        f.columnconfigure(1, weight=1)
        box = ttk.Frame(f)
        box.grid(row=0, column=0, sticky="nsw", padx=8, pady=6)
        self.volt_box = tk.Label(box, text="0.0 V", width=9, font=("Consolas", 26, "bold"), bg=IDLE, fg=TEXT)
        self.volt_box.pack(fill="x")
        self.lbl_coil = ttk.Label(box, text="", style="Stat.TLabel")
        self.lbl_coil.pack(anchor="w", pady=(4, 0))
        self.lbl_analog = ttk.Label(box, text="", style="Stat.TLabel")
        self.lbl_analog.pack(anchor="w")
        self.lbl_plc = ttk.Label(box, text="", style="Muted.TLabel", wraplength=240)
        self.lbl_plc.pack(anchor="w")
        self.scope = tk.Canvas(f, height=150, bg=FIELD, highlightthickness=0)
        self.scope.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=6)
        return f

    # ---- cycle log tab
    def _build_log_tab(self, nb):
        f = ttk.Frame(nb, padding=8)
        f.rowconfigure(2, weight=1)
        f.columnconfigure(0, weight=1)
        stats = ttk.Frame(f)
        stats.grid(row=0, column=0, sticky="ew")
        self.stat_labels = {}
        for i, (key, title) in enumerate([("count", "Cycles"), ("last", "Last (s)"), ("avg", "Average (s)"),
                                          ("min", "Min (s)"), ("max", "Max (s)"), ("spread_ms", "Spread (ms)"),
                                          ("std_ms", "Std dev (ms)"), ("bad", "Out of tol.")]):
            cell = ttk.Frame(stats)
            cell.grid(row=i // 4, column=i % 4, sticky="w", padx=6, pady=3)
            ttk.Label(cell, text=title, style="Muted.TLabel").pack(anchor="w")
            lbl = ttk.Label(cell, text="-", font=("Consolas", 15, "bold"))
            lbl.pack(anchor="w")
            self.stat_labels[key] = lbl
        for c in range(4):
            stats.columnconfigure(c, weight=1)

        opts = ttk.Frame(f)
        opts.grid(row=1, column=0, sticky="ew", pady=6)
        self.var_tol = tk.DoubleVar(value=self.cfg["cycle"]["tolerance_pct"])
        self.var_avg = tk.IntVar(value=self.cfg["cycle"]["average_n"])
        self.var_nom = tk.DoubleVar(value=self.cfg["cycle"]["nominal_s"])
        for i, (txt, var, w) in enumerate([("Tolerance %", self.var_tol, 6), ("Average of last N", self.var_avg, 5),
                                           ("Nominal cycle s (0 = auto)", self.var_nom, 8)]):
            ttk.Label(opts, text=txt).grid(row=0, column=2 * i, padx=(6, 2))
            e = ttk.Entry(opts, textvariable=var, width=w)
            e.grid(row=0, column=2 * i + 1)
            e.bind("<Return>", lambda _e: self.apply_cycle())
            e.bind("<FocusOut>", lambda _e: self.apply_cycle())

        cols = ("no", "time", "cycle", "delta", "dev", "status")
        self.tree = ttk.Treeview(f, columns=cols, show="headings")
        for col, txt, w in zip(cols, ("#", "Touch time", "Cycle (s)", "Δ prev (ms)", "Dev %", "Status"),
                               (50, 120, 90, 100, 80, 80)):
            self.tree.heading(col, text=txt)
            self.tree.column(col, width=w, anchor="center")
        self.tree.tag_configure("OK", foreground=GOOD)
        self.tree.tag_configure("SLOW", foreground=BAD)
        self.tree.tag_configure("FAST", foreground=WARN)
        self.tree.tag_configure("START", foreground=ACCENT)
        self.tree.tag_configure("FIRST", foreground=TEXT)
        self.tree.grid(row=2, column=0, sticky="nsew")
        sb = ttk.Scrollbar(f, orient="vertical", command=self.tree.yview)
        sb.grid(row=2, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)

        btns = ttk.Frame(f)
        btns.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(btns, text="New session (clear)", command=self.reset_log).pack(side="left")
        ttk.Button(btns, text="Export session CSV...", command=self.export_log).pack(side="left", padx=6)
        ttk.Button(btns, text="Open log folder", command=self.open_logs).pack(side="left")
        ttk.Button(btns, text="Manual hit (test)", command=lambda: self.events.put(("hit", time.time()))).pack(side="right")
        self.lbl_csv = ttk.Label(f, text=f"Saved to: {self.cycle_log.csv_path()}", style="Muted.TLabel")
        self.lbl_csv.grid(row=4, column=0, sticky="w", pady=(4, 0))
        return f

    # ---- decision line tab
    def _build_detect_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        f.columnconfigure(1, weight=1)
        s = self.det_settings
        self.det_vars = {}
        rows = [("band_px", "Line thickness (px)", 1, 40, 1), ("h_low", "Yellow hue low", 0, 179, 1),
                ("h_high", "Yellow hue high", 0, 179, 1), ("s_min", "Min saturation", 0, 255, 1),
                ("v_min", "Min brightness", 0, 255, 1), ("on_pct", "Touch at yellow % of line", 0.5, 80, 0.5),
                ("off_pct", "Release below %", 0, 50, 0.5), ("holdoff_ms", "Hold-off between hits (ms)", 0, 5000, 50)]
        for r, (key, txt, lo, hi, step) in enumerate(rows):
            ttk.Label(f, text=txt).grid(row=r, column=0, sticky="w", pady=3)
            var = tk.DoubleVar(value=getattr(s, key))
            self.det_vars[key] = var
            val = ttk.Label(f, text="", width=7, style="Stat.TLabel")
            val.grid(row=r, column=2, sticky="e")

            def changed(_v=None, key=key, var=var, val=val, step=step):
                v = round(var.get() / step) * step
                v = int(v) if step >= 1 else round(v, 1)
                setattr(self.det_settings, key, v)
                val.configure(text=str(v))
            ttk.Scale(f, from_=lo, to=hi, variable=var, command=changed).grid(row=r, column=1, sticky="ew", padx=8)
            changed()
        r = len(rows)
        self.var_mask = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Show yellow mask on the line", variable=self.var_mask).grid(row=r, column=0, sticky="w", pady=8)
        pre = ttk.Frame(f)
        pre.grid(row=r + 1, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Button(pre, text="Vertical line (centre)", command=lambda: self.set_line([[0.5, 0.05], [0.5, 0.95]])).pack(side="left")
        ttk.Button(pre, text="Horizontal line (centre)", command=lambda: self.set_line([[0.05, 0.5], [0.95, 0.5]])).pack(side="left", padx=6)
        ttk.Button(pre, text="Save settings", command=self.save_config).pack(side="left")
        ttk.Label(f, style="Muted.TLabel", wraplength=480, justify="left",
                  text="Blue rollers are ignored. When the yellow share of the line rises above 'Touch at', one hit is "
                       "logged (the touch time). It must fall below 'Release' and the hold-off must pass before the "
                       "next hit counts, so one passage of the yellow roller = one entry in the log.\n"
                       "Timing resolution = one camera frame (about 14 ms at 70 fps).").grid(row=r + 2, column=0, columnspan=3, sticky="w", pady=8)
        return f

    # ---- PLC tab
    def _build_plc_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        p = self.cfg["plc"]
        a = p["analog"]
        self.plc_vars = {
            "mode": tk.StringVar(value=p["mode"]), "ip": tk.StringVar(value=p["ip"]),
            "port": tk.StringVar(value=str(p["port"])), "unit_id": tk.StringVar(value=str(p["unit_id"])),
            "output_coil": tk.StringVar(value=str(p["output_coil"])), "output_mode": tk.StringVar(value=p["output_mode"]),
            "pulse_ms": tk.StringVar(value=str(p["pulse_ms"])), "high_v": tk.StringVar(value=str(p["high_v"])),
            "output_enabled": tk.BooleanVar(value=False),          # always starts OFF
            "a_enabled": tk.BooleanVar(value=a["enabled"]), "a_address": tk.StringVar(value=str(a["address"])),
            "a_kind": tk.StringVar(value=a["kind"]), "a_raw_min": tk.StringVar(value=str(a["raw_min"])),
            "a_raw_max": tk.StringVar(value=str(a["raw_max"])), "a_v_min": tk.StringVar(value=str(a["v_min"])),
            "a_v_max": tk.StringVar(value=str(a["v_max"])),
        }
        v = self.plc_vars
        r = 0

        def row(label, widget):
            nonlocal r
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            widget.grid(row=r, column=1, sticky="w", padx=8)
            r += 1
        row("Mode", ttk.Combobox(f, textvariable=v["mode"], values=["simulator", "modbus"], state="readonly", width=14))
        row("PLC IP", ttk.Entry(f, textvariable=v["ip"], width=16))
        row("Port", ttk.Entry(f, textvariable=v["port"], width=8))
        row("Unit ID", ttk.Entry(f, textvariable=v["unit_id"], width=8))
        cb = ttk.Frame(f)
        ttk.Button(cb, text="Connect", style="Go.TButton", command=self.plc_connect).pack(side="left")
        ttk.Button(cb, text="Disconnect", command=self.plc.disconnect).pack(side="left", padx=6)
        row("", cb)
        ttk.Separator(f).grid(row=r, column=0, columnspan=2, sticky="ew", pady=8); r += 1
        ttk.Label(f, text="Output (yellow roller on the line -> coil ON -> 24 V)", style="Head.TLabel").grid(row=r, column=0, columnspan=2, sticky="w"); r += 1
        row("Output coil (M address)", ttk.Entry(f, textvariable=v["output_coil"], width=8))
        row("Output mode", ttk.Combobox(f, textvariable=v["output_mode"], values=["pulse", "follow"], state="readonly", width=10))
        row("Pulse length (ms)", ttk.Entry(f, textvariable=v["pulse_ms"], width=8))
        row("HIGH level (V)", ttk.Entry(f, textvariable=v["high_v"], width=8))
        row("", ttk.Checkbutton(f, text="PLC output enabled (writes the coil)", variable=v["output_enabled"],
                                command=self.on_output_enable))
        tb = ttk.Frame(f)
        ttk.Button(tb, text="Apply", command=self.apply_plc).pack(side="left")
        ttk.Button(tb, text="Test pulse", command=self.test_pulse).pack(side="left", padx=6)
        row("", tb)
        ttk.Separator(f).grid(row=r, column=0, columnspan=2, sticky="ew", pady=8); r += 1
        ttk.Label(f, text="Analog voltage input (optional)", style="Head.TLabel").grid(row=r, column=0, columnspan=2, sticky="w"); r += 1
        row("", ttk.Checkbutton(f, text="Read analog register", variable=v["a_enabled"]))
        row("Register address", ttk.Entry(f, textvariable=v["a_address"], width=8))
        row("Register type", ttk.Combobox(f, textvariable=v["a_kind"], values=["holding", "input"], state="readonly", width=10))
        sc = ttk.Frame(f)
        for key, w in (("a_raw_min", 7), ("a_raw_max", 7)):
            ttk.Entry(sc, textvariable=v[key], width=w).pack(side="left", padx=(0, 4))
        ttk.Label(sc, text="raw  ->").pack(side="left", padx=4)
        for key in ("a_v_min", "a_v_max"):
            ttk.Entry(sc, textvariable=v[key], width=6).pack(side="left", padx=(0, 4))
        ttk.Label(sc, text="V").pack(side="left")
        row("Scaling", sc)
        ttk.Label(f, style="Muted.TLabel", wraplength=470, justify="left",
                  text="M140 (conveyor) and M141 (feeder) are refused. Set the scaling to your analog module's "
                       "range (the 0-32000 -> 0-10 V default is only a placeholder). The output always starts "
                       "disabled; with it disabled the panel still shows the logic voltage, nothing is written.").grid(row=r, column=0, columnspan=2, sticky="w", pady=8)
        return f

    # ---- camera tab
    def _build_camera_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        c = self.cfg["camera"]
        sim = c["simulator"]
        self.cam_vars = {
            "source": tk.StringVar(value=c["source"]),
            "rollers": tk.StringVar(value=str(sim["rollers"])), "pitch_px": tk.StringVar(value=str(sim["pitch_px"])),
            "speed_px_s": tk.StringVar(value=str(sim["speed_px_s"])), "wobble_pct": tk.StringVar(value=str(sim["wobble_pct"])),
            "fps": tk.StringVar(value=str(sim["fps"])),
            "aravis_device_id": tk.StringVar(value=c["aravis_device_id"]),
            "exposure_us": tk.StringVar(value="" if c["exposure_us"] is None else str(c["exposure_us"])),
            "gain": tk.StringVar(value="" if c["gain"] is None else str(c["gain"])),
            "opencv_index": tk.StringVar(value=str(c["opencv_index"])),
            "file_path": tk.StringVar(value=c["file_path"]),
        }
        v = self.cam_vars
        r = 0

        def row(label, widget):
            nonlocal r
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            widget.grid(row=r, column=1, sticky="w", padx=8)
            r += 1

        def head(text):
            nonlocal r
            ttk.Label(f, text=text, style="Head.TLabel").grid(row=r, column=0, columnspan=2, sticky="w", pady=(10, 2))
            r += 1
        row("Source", ttk.Combobox(f, textvariable=v["source"], values=list(SOURCES), state="readonly", width=14))
        head("Simulator (no hardware)")
        row("Rollers in chain loop", ttk.Entry(f, textvariable=v["rollers"], width=8))
        row("Roller pitch (px)", ttk.Entry(f, textvariable=v["pitch_px"], width=8))
        row("Chain speed (px/s)", ttk.Entry(f, textvariable=v["speed_px_s"], width=8))
        row("Speed wobble (%)", ttk.Entry(f, textvariable=v["wobble_pct"], width=8))
        row("Frame rate", ttk.Entry(f, textvariable=v["fps"], width=8))
        head("Industrial camera (Aravis, Linux - HIFLY MV518UC)")
        row("Device ID (empty = first)", ttk.Entry(f, textvariable=v["aravis_device_id"], width=24))
        row("Exposure (us, empty = camera)", ttk.Entry(f, textvariable=v["exposure_us"], width=10))
        row("Gain (empty = camera)", ttk.Entry(f, textvariable=v["gain"], width=10))
        head("OpenCV camera (Windows / USB)")
        row("Camera index", ttk.Entry(f, textvariable=v["opencv_index"], width=8))
        head("Video file")
        fb = ttk.Frame(f)
        ttk.Entry(fb, textvariable=v["file_path"], width=34).pack(side="left")
        ttk.Button(fb, text="...", width=3, command=self.browse_video).pack(side="left", padx=4)
        row("File", fb)
        ttk.Button(f, text="Apply and restart camera", style="Go.TButton", command=self.apply_camera).grid(row=r, column=0, columnspan=2, sticky="w", pady=12)
        r += 1
        self.lbl_caminfo = ttk.Label(f, text="", style="Muted.TLabel", wraplength=470, justify="left")
        self.lbl_caminfo.grid(row=r, column=0, columnspan=2, sticky="w")
        return f

    # ------------------------------------------------------------------ camera
    def start_camera(self):
        if self.worker:
            return
        self.worker = CaptureWorker(self.cfg["camera"], self.detector, self.plc, self.events)
        self.worker.start()
        self.btn_cam.configure(text="Stop camera", style="Stop.TButton")

    def stop_camera(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.plc.on_touch_state(False)
        self.btn_cam.configure(text="Start camera", style="Go.TButton")

    def toggle_camera(self):
        self.stop_camera() if self.worker else self.start_camera()

    def apply_camera(self):
        v, c = self.cam_vars, self.cfg["camera"]
        try:
            c["source"] = v["source"].get()
            c["simulator"] = {"rollers": int(v["rollers"].get()), "pitch_px": float(v["pitch_px"].get()),
                              "speed_px_s": float(v["speed_px_s"].get()), "wobble_pct": float(v["wobble_pct"].get()),
                              "fps": float(v["fps"].get())}
            c["aravis_device_id"] = v["aravis_device_id"].get().strip()
            c["exposure_us"] = float(v["exposure_us"].get()) if v["exposure_us"].get().strip() else None
            c["gain"] = float(v["gain"].get()) if v["gain"].get().strip() else None
            c["opencv_index"] = int(v["opencv_index"].get())
            c["file_path"] = v["file_path"].get().strip()
        except ValueError as exc:
            messagebox.showerror("Camera", f"Please check the numbers: {exc}")
            return
        self.stop_camera()
        self.reset_log()
        self.save_config()
        self.start_camera()

    def browse_video(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        if p:
            self.cam_vars["file_path"].set(p)

    # ------------------------------------------------------------------ decision line (mouse)
    def _to_norm(self, x, y):
        if not self._view:
            return None
        x0, y0, sc, w, h = self._view
        return (min(1.0, max(0.0, (x - x0) / (w * sc))), min(1.0, max(0.0, (y - y0) / (h * sc))))

    def _to_canvas(self, p):
        x0, y0, sc, w, h = self._view
        return x0 + p[0] * w * sc, y0 + p[1] * h * sc

    def on_press(self, e):
        if not self._view:
            return
        if e.state & 0x0001:                                   # Shift = draw a new line
            n = self._to_norm(e.x, e.y)
            self.det_settings.line = [list(n), list(n)]
            self._drag = 1
            return
        for i, p in enumerate(self.det_settings.line):
            cx, cy = self._to_canvas(p)
            if abs(cx - e.x) < 16 and abs(cy - e.y) < 16:
                self._drag = i
                return
        self._drag = None

    def on_motion(self, e):
        if self._drag is None:
            return
        n = self._to_norm(e.x, e.y)
        line = [list(p) for p in self.det_settings.line]
        line[self._drag] = list(n)
        self.det_settings.line = line

    def on_release(self, _e):
        if self._drag is not None:
            self._drag = None
            self.save_config()

    def set_line(self, line):
        self.det_settings.line = line
        self.save_config()

    def on_pick_colour(self, e):
        n = self._to_norm(e.x, e.y)
        if n is None or self._last_frame is None:
            return
        h, s, v = sample_hue(self._last_frame, *n)
        if s < 60 or v < 60:
            messagebox.showinfo("Pick colour", f"That spot is not colourful enough (H{h} S{s} V{v}). "
                                               "Right-click on the yellow roller.")
            return
        for key, val in (("h_low", max(0, h - 10)), ("h_high", min(179, h + 10)),
                         ("s_min", max(40, int(s * 0.5))), ("v_min", max(40, int(v * 0.5)))):
            self.det_vars[key].set(val)
            setattr(self.det_settings, key, val)
        self.set_status(f"Yellow colour learned: hue {h}, saturation {s}, brightness {v}")
        self.save_config()

    # ------------------------------------------------------------------ cycle log
    def apply_cycle(self):
        try:
            self.cycle_log.tolerance_pct = float(self.var_tol.get())
            self.cycle_log.average_n = max(1, int(self.var_avg.get()))
            self.cycle_log.nominal_s = max(0.0, float(self.var_nom.get()))
        except (ValueError, tk.TclError):
            return
        self.save_config()

    def on_hit(self, ts):
        out = ""
        if self.plc.cfg.get("output_enabled") and self.plc.output_coil() is not None:
            out = f"M{self.plc.output_coil()}"
        fps = self.worker.fps if self.worker else 0.0
        rec = self.cycle_log.add_hit(ts, fps=fps, plc_output=out)
        self.hit_marks.append(ts)
        self.hit_marks = self.hit_marks[-50:]
        fmt = lambda v, n: "-" if v is None else f"{v:.{n}f}"
        dev = "-" if rec.dev_pct is None else f"{rec.dev_pct:+.2f}"
        delta = "-" if rec.delta_ms is None else f"{rec.delta_ms:+.1f}"
        self.tree.insert("", 0, values=(rec.hit_no, rec.time_text, fmt(rec.cycle_s, 3), delta, dev, rec.status),
                         tags=(rec.status,))
        kids = self.tree.get_children()
        for k in kids[1000:]:
            self.tree.delete(k)
        self.update_stats()

    def update_stats(self):
        st = self.cycle_log.stats()
        for key, lbl in self.stat_labels.items():
            val = st.get(key)
            if val is None:
                text = "-"
            elif key in ("count", "bad"):
                text = str(val)
            elif key.endswith("_ms"):
                text = f"{val:.1f}"
            else:
                text = f"{val:.3f}"
            colour = TEXT
            if key == "bad" and val:
                colour = BAD
            lbl.configure(text=text, foreground=colour)

    def reset_log(self):
        self.cycle_log.reset()
        self.detector.reset()
        self.tree.delete(*self.tree.get_children())
        self.hit_marks = []
        self.update_stats()
        self.set_status("New session: timing starts at the next yellow touch")

    def export_log(self):
        if not self.cycle_log.records:
            messagebox.showinfo("Export", "No touches logged yet.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialdir=LOG_DIR,
                                         initialfile=f"session_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        if p:
            self.cycle_log.export(p)
            self.set_status(f"Exported {p}")

    def open_logs(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(LOG_DIR)                       # noqa
            elif sys.platform == "darwin":
                subprocess.Popen(["open", LOG_DIR])
            else:
                subprocess.Popen(["xdg-open", LOG_DIR])
        except Exception as exc:
            messagebox.showinfo("Logs", f"Log folder: {LOG_DIR}\n({exc})")

    # ------------------------------------------------------------------ PLC
    def _read_plc_vars(self):
        v, p = self.plc_vars, self.cfg["plc"]
        coil = v["output_coil"].get().strip()
        if coil:
            coil = int(coil)
            why = PLCLink.check_coil(coil)
            if why:
                raise ValueError(why)
        p.update({"mode": v["mode"].get(), "ip": v["ip"].get().strip(), "port": int(v["port"].get()),
                  "unit_id": int(v["unit_id"].get()), "output_coil": coil, "output_mode": v["output_mode"].get(),
                  "pulse_ms": int(v["pulse_ms"].get()), "high_v": float(v["high_v"].get())})
        p["analog"].update({"enabled": v["a_enabled"].get(), "address": int(v["a_address"].get()),
                            "kind": v["a_kind"].get(), "raw_min": float(v["a_raw_min"].get()),
                            "raw_max": float(v["a_raw_max"].get()), "v_min": float(v["a_v_min"].get()),
                            "v_max": float(v["a_v_max"].get())})

    def apply_plc(self):
        try:
            self._read_plc_vars()
        except ValueError as exc:
            messagebox.showerror("PLC", f"Please check the PLC settings: {exc}")
            return False
        self.save_config()
        return True

    def plc_connect(self):
        if self.apply_plc():
            threading.Thread(target=self.plc.connect, daemon=True).start()

    def on_output_enable(self):
        var = self.plc_vars["output_enabled"]
        if var.get():
            if not self.apply_plc():
                var.set(False)
                return
            coil = self.cfg["plc"]["output_coil"]
            if coil == "":
                messagebox.showwarning("PLC output", "Set the output coil first.")
                var.set(False)
                return
            msg = f"Write coil M{coil} on the PLC at every yellow touch?"
            if coil in EJECTOR_COILS and self.cfg["plc"]["mode"] == "modbus":
                msg += (f"\n\nM{coil} is an EJECTOR VALVE coil (relay {coil - 99}). "
                        "Make sure nobody is at the nozzles.")
            if not messagebox.askyesno("PLC output", msg):
                var.set(False)
                return
        self.cfg["plc"]["output_enabled"] = bool(var.get())
        if not var.get():
            self.plc.set_logic(False)

    def test_pulse(self):
        if not self.apply_plc():
            return
        mode = self.cfg["plc"].get("output_mode")
        self.cfg["plc"]["output_mode"] = "pulse"
        self.plc.on_hit()
        self.cfg["plc"]["output_mode"] = mode

    # ------------------------------------------------------------------ periodic updates
    def _tick_events(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "hit":
                    self.on_hit(data)
                elif kind == "error":
                    self.set_status(data, BAD)
                    self.lbl_caminfo.configure(text=data)
                elif kind == "status":
                    self.set_status(data)
                    if data.startswith("Camera running"):
                        self.lbl_caminfo.configure(text=data)
        except queue.Empty:
            pass
        self.after(50, self._tick_events)

    def _tick_view(self):
        try:
            self._draw_view()
        finally:
            self.after(33, self._tick_view)

    def _draw_view(self):
        latest = self.worker.get_latest() if self.worker else None
        if self.worker:
            self.worker.want_mask = bool(self.var_mask.get())
        cw, ch = max(10, self.canvas.winfo_width()), max(10, self.canvas.winfo_height())
        if latest is None:
            return
        frame, res = latest
        self._last_frame = frame
        fh, fw = frame.shape[:2]
        sc = min(cw / fw, ch / fh)
        dw, dh = max(1, int(fw * sc)), max(1, int(fh * sc))
        x0, y0 = (cw - dw) // 2, (ch - dh) // 2
        self._view = (x0, y0, sc, fw, fh)
        img = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)

        if res.mask is not None:
            m = cv2.resize(res.mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
            img[m > 0] = (255, 0, 255)
        (x1, y1), (x2, y2) = self.det_settings.line
        p1 = (int(x1 * (dw - 1)), int(y1 * (dh - 1)))
        p2 = (int(x2 * (dw - 1)), int(y2 * (dh - 1)))
        band = max(1, int(self.det_settings.band_px * dw / min(640, fw)))   # band_px is in detection pixels
        overlay = img.copy()
        cv2.line(overlay, p1, p2, (255, 255, 255), band + 6)
        img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
        colour = (0, 0, 255) if res.touching else (207, 184, 34)       # red when touching, accent otherwise
        cv2.line(img, p1, p2, colour, 2, cv2.LINE_AA)
        for p in (p1, p2):
            cv2.circle(img, p, 8, colour, 2, cv2.LINE_AA)
        cv2.putText(img, "DECISION LINE", (p1[0] + 10, p1[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(x0, y0, anchor="nw", image=self._photo)

        self.led.itemconfigure(self.led_item, fill=YELLOW if res.touching else IDLE)
        self.lbl_touch.configure(text="YELLOW ROLLER ON THE LINE" if res.touching else "Waiting for yellow roller",
                                 foreground=YELLOW if res.touching else TEXT)
        self.lbl_pct.configure(text=f"yellow {res.yellow_pct:5.1f}%  blue {res.blue_pct:5.1f}%")
        self.lbl_fps.configure(text=f"{self.worker.fps:5.1f} fps")

    def _tick_scope(self):
        try:
            self._draw_scope()
        finally:
            self.after(100, self._tick_scope)

    def _draw_scope(self):
        p = self.cfg["plc"]
        out_v = self.plc.output_voltage()
        on = out_v > 0
        self.volt_box.configure(text=f"{out_v:.1f} V", bg=GOOD if on else IDLE, fg="#000000" if on else TEXT)
        coil = self.plc.output_coil()
        src = "PLC readback" if self.plc.readback is not None else ("logic only" if not p.get("output_enabled") else "commanded")
        self.lbl_coil.configure(text=f"{'M' + str(coil) if coil is not None else 'no coil'}  {'ON ' if on else 'OFF'}  ({src})")
        av = self.plc.analog_v
        self.lbl_analog.configure(text="" if av is None else f"Analog: {av:6.2f} V")
        self.lbl_plc.configure(text=f"PLC: {self.plc.status}")

        c = self.scope
        w, h = max(50, c.winfo_width()), max(50, c.winfo_height())
        c.delete("all")
        span = 10.0
        now = time.time()
        vmax = max(float(p.get("high_v", 24)), float(p["analog"].get("v_max", 10)) if p["analog"].get("enabled") else 0) * 1.15
        vmax = max(vmax, 1.0)
        pad_l, pad_b = 34, 16
        ytop = 6
        sy = lambda v: h - pad_b - (v / vmax) * (h - pad_b - ytop)
        sx = lambda t: pad_l + (t - (now - span)) / span * (w - pad_l - 6)
        for gv in (0, float(p.get("high_v", 24)) / 2, float(p.get("high_v", 24))):
            y = sy(gv)
            c.create_line(pad_l, y, w - 6, y, fill=BORDER, dash=(2, 3))
            c.create_text(pad_l - 4, y, text=f"{gv:g}V", anchor="e", fill=MUTED, font=("Consolas", 8))
        for s in range(0, 11, 2):
            x = sx(now - span + s)
            c.create_text(x, h - 6, text=f"-{10 - s}s", fill=MUTED, font=("Consolas", 8))
        for t in self.hit_marks:
            if t >= now - span:
                x = sx(t)
                c.create_line(x, ytop, x, h - pad_b, fill=YELLOW, dash=(3, 2))
        hist = [e for e in self.plc.history_snapshot() if e[0] >= now - span]
        if len(hist) > 1:
            pts = []
            prev = None
            for t, v, _a in hist:
                if prev is not None and v != prev:
                    pts += [sx(t), sy(prev)]               # square edges, like a scope
                pts += [sx(t), sy(v)]
                prev = v
            c.create_line(*pts, fill=GOOD, width=2)
            apts = [(sx(t), sy(a)) for t, _v, a in hist if a is not None]
            if len(apts) > 1:
                c.create_line(*[q for pt in apts for q in pt], fill=WARN, width=2)
        c.create_text(w - 8, 10, anchor="ne", fill=GOOD, text="digital out", font=("Consolas", 8))
        if p["analog"].get("enabled"):
            c.create_text(w - 8, 22, anchor="ne", fill=WARN, text="analog in", font=("Consolas", 8))

    # ------------------------------------------------------------------ misc
    def set_status(self, text, colour=MUTED):
        self.lbl_status.configure(text=text[:140], foreground=colour)

    def save_config(self):
        self.cfg["detector"] = self.det_settings.to_dict()
        self.cfg["cycle"] = {"tolerance_pct": self.cycle_log.tolerance_pct, "average_n": self.cycle_log.average_n,
                             "nominal_s": self.cycle_log.nominal_s}
        data = json.loads(json.dumps(self.cfg))
        data["plc"]["output_enabled"] = False            # never saved as ON
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError as exc:
            self.set_status(f"Settings not saved: {exc}", BAD)

    def on_close(self):
        self.save_config()
        self.stop_camera()
        self.plc.shutdown()
        self.destroy()


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
