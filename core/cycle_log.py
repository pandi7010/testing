"""Cycle timing: every yellow-roller hit closes one full chain cycle.

cycle_s     = this hit time - previous hit time (one complete loop of the chain)
delta_ms    = cycle_s - previous cycle_s (how much this loop differs from the last one)
ref_s       = reference cycle: the fixed nominal value if set, else the average of the last N cycles
dev_pct     = (cycle_s - ref_s) / ref_s * 100
status      = OK when |dev_pct| <= tolerance, else SLOW (longer) or FAST (shorter); START for the first hit

Every hit is appended to logs/cycle_log_YYYYMMDD.csv.
"""
import csv
import os
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

CSV_HEADER = ["datetime", "epoch_s", "hit_no", "cycle_no", "cycle_s", "delta_ms", "ref_s", "dev_pct",
              "status", "fps", "plc_output"]


@dataclass
class CycleRecord:
    hit_no: int
    cycle_no: int             # 0 for the first (START) hit
    timestamp: float
    cycle_s: Optional[float]
    delta_ms: Optional[float]
    ref_s: Optional[float]
    dev_pct: Optional[float]
    status: str

    @property
    def time_text(self):
        return datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S.%f")[:-3]


class CycleLog:
    def __init__(self, log_dir, tolerance_pct=2.0, average_n=10, nominal_s=0.0):
        self.log_dir = log_dir
        self.tolerance_pct = float(tolerance_pct)
        self.average_n = max(1, int(average_n))
        self.nominal_s = float(nominal_s or 0.0)
        self.records: List[CycleRecord] = []
        self.session_started = datetime.now()

    def reset(self):
        self.records = []
        self.session_started = datetime.now()

    @property
    def cycles(self):
        return [r.cycle_s for r in self.records if r.cycle_s is not None]

    def reference(self):
        if self.nominal_s > 0:
            return self.nominal_s
        c = self.cycles[-self.average_n:]
        return statistics.fmean(c) if c else None

    def add_hit(self, timestamp, fps=0.0, plc_output="", write_csv=True) -> CycleRecord:
        prev = self.records[-1] if self.records else None
        if prev is None:
            rec = CycleRecord(1, 0, timestamp, None, None, None, None, "START")
        else:
            cycle = timestamp - prev.timestamp
            ref = self.reference()          # reference from the cycles BEFORE this one
            delta = None if prev.cycle_s is None else (cycle - prev.cycle_s) * 1000.0
            if ref is None:
                dev, status = None, "FIRST"
            else:
                dev = (cycle - ref) / ref * 100.0
                status = "OK" if abs(dev) <= self.tolerance_pct else ("SLOW" if dev > 0 else "FAST")
            rec = CycleRecord(prev.hit_no + 1, prev.cycle_no + 1, timestamp, cycle, delta, ref, dev, status)
        self.records.append(rec)
        if write_csv and self.log_dir:
            self._write(rec, fps, plc_output)
        return rec

    def csv_path(self, when=None):
        when = when or datetime.now()
        return os.path.join(self.log_dir, f"cycle_log_{when:%Y%m%d}.csv")

    def _write(self, rec, fps, plc_output):
        os.makedirs(self.log_dir, exist_ok=True)
        path = self.csv_path(datetime.fromtimestamp(rec.timestamp))
        new = not os.path.exists(path)
        f2 = lambda v, n: "" if v is None else f"{v:.{n}f}"
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(CSV_HEADER)
            w.writerow([datetime.fromtimestamp(rec.timestamp).isoformat(timespec="milliseconds"),
                        f"{rec.timestamp:.4f}", rec.hit_no, rec.cycle_no, f2(rec.cycle_s, 4), f2(rec.delta_ms, 1),
                        f2(rec.ref_s, 4), f2(rec.dev_pct, 3), rec.status, f"{fps:.1f}", plc_output])

    def stats(self):
        c = self.cycles
        if not c:
            return {"count": 0}
        out = {"count": len(c), "avg": statistics.fmean(c), "min": min(c), "max": max(c), "last": c[-1]}
        out["spread_ms"] = (out["max"] - out["min"]) * 1000.0
        out["std_ms"] = statistics.pstdev(c) * 1000.0 if len(c) > 1 else 0.0
        out["bad"] = sum(1 for r in self.records if r.status in ("SLOW", "FAST"))
        return out

    def export(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["hit_no", "cycle_no", "time", "cycle_s", "delta_ms", "ref_s", "dev_pct", "status"])
            for r in self.records:
                w.writerow([r.hit_no, r.cycle_no, r.time_text,
                            "" if r.cycle_s is None else f"{r.cycle_s:.4f}",
                            "" if r.delta_ms is None else f"{r.delta_ms:.1f}",
                            "" if r.ref_s is None else f"{r.ref_s:.4f}",
                            "" if r.dev_pct is None else f"{r.dev_pct:.3f}", r.status])
