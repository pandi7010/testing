"""Core tests: no camera, no real PLC.  Run:  python -m unittest discover -s tests"""
import os
import sys
import tempfile
import threading
import time
import socketserver
import struct
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.camera import SimulatorSource
from core.detector import LineDetector, DetectorSettings
from core.cycle_log import CycleLog
from core.plc import ModbusTCPClient, PLCLink, scale


def run_sim(seconds, **kw):
    t0 = [1000.0]
    sim = SimulatorSource(realtime=False, clock=lambda: t0[0], **kw)
    sim.open()
    det = LineDetector(DetectorSettings())
    hits = []
    for _ in range(int(seconds * sim.fps)):
        frame, ts = sim.read()
        r = det.process(frame, ts)
        if r.hit:
            hits.append(ts)
    return sim, hits


class DetectorTest(unittest.TestCase):
    def test_one_hit_per_loop_and_cycle_matches(self):
        sim, hits = run_sim(20, rollers=24, pitch_px=70, speed_px_s=420, fps=60)
        cycle = sim.nominal_cycle_s     # 4.0 s
        self.assertGreaterEqual(len(hits), 4)
        for a, b in zip(hits, hits[1:]):
            self.assertAlmostEqual(b - a, cycle, delta=2.0 / sim.fps)

    def test_blue_rollers_never_hit(self):
        sim = SimulatorSource(realtime=False, clock=lambda: 0.0, rollers=24)
        sim.open()
        det = LineDetector(DetectorSettings())
        sim.pos = 0
        # move so that only blue rollers pass the line: positions where the yellow roller is off-screen
        hit = False
        for _ in range(30):
            frame, ts = sim.read()
            hit |= det.process(frame, ts).hit
        self.assertFalse(hit)


class CycleLogTest(unittest.TestCase):
    def test_status(self):
        with tempfile.TemporaryDirectory() as d:
            log = CycleLog(d, tolerance_pct=2.0, average_n=5)
            t = 0.0
            recs = [log.add_hit(t)]
            for c in (4.0, 4.0, 4.0, 4.3, 3.8):
                t += c
                recs.append(log.add_hit(t))
            self.assertEqual([r.status for r in recs], ["START", "FIRST", "OK", "OK", "SLOW", "FAST"])
            self.assertTrue(os.path.exists(log.csv_path(__import__("datetime").datetime.fromtimestamp(0))))
            self.assertAlmostEqual(log.stats()["spread_ms"], 500.0, places=3)


class FakeModbus(socketserver.BaseRequestHandler):
    coils = {}

    def handle(self):
        while True:
            head = self.request.recv(7)
            if len(head) < 7:
                return
            tid, pid, length, uid = struct.unpack(">HHHB", head)
            pdu = self.request.recv(length - 1)
            fc = pdu[0]
            if fc == 5:
                addr, val = struct.unpack(">HH", pdu[1:5])
                FakeModbus.coils[addr] = val == 0xFF00
                resp = pdu
            elif fc == 1:
                addr, n = struct.unpack(">HH", pdu[1:5])
                resp = bytes([1, 1, int(FakeModbus.coils.get(addr, False))])
            elif fc in (3, 4):
                addr, n = struct.unpack(">HH", pdu[1:5])
                resp = bytes([fc, 2 * n]) + struct.pack(">" + "H" * n, *([16000] * n))
            else:
                resp = bytes([fc | 0x80, 1])
            self.request.sendall(struct.pack(">HHHB", tid, 0, len(resp) + 1, uid) + resp)


class PLCTest(unittest.TestCase):
    def setUp(self):
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeModbus)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_client(self):
        c = ModbusTCPClient("127.0.0.1", self.port)
        c.connect()
        c.write_coil(150, True)
        self.assertEqual(c.read_coils(150), [True])
        self.assertEqual(c.read_registers(10), [16000])
        c.close()

    def test_pulse_and_voltage(self):
        cfg = {"mode": "modbus", "ip": "127.0.0.1", "port": self.port, "output_coil": 150,
               "output_enabled": True, "pulse_ms": 150, "high_v": 24.0,
               "analog": {"enabled": True, "address": 0, "raw_min": 0, "raw_max": 32000, "v_min": 0, "v_max": 10}}
        link = PLCLink(cfg, log=lambda m: None)
        self.assertTrue(link.connect())
        link.on_hit()
        time.sleep(0.08)
        self.assertTrue(FakeModbus.coils[150])
        self.assertEqual(link.output_voltage(), 24.0)
        self.assertAlmostEqual(link.analog_v, 5.0, places=3)
        time.sleep(0.25)
        self.assertFalse(FakeModbus.coils[150])
        self.assertEqual(link.output_voltage(), 0.0)
        link.shutdown()

    def test_protected_coils_refused(self):
        for addr in (140, 141):
            cfg = {"mode": "modbus", "ip": "127.0.0.1", "port": self.port, "output_coil": addr,
                   "output_enabled": True}
            link = PLCLink(cfg, log=lambda m: None)
            link.connect()
            FakeModbus.coils.pop(addr, None)
            link.set_logic(True)
            time.sleep(0.05)
            self.assertNotIn(addr, FakeModbus.coils)
            link.shutdown()

    def test_disabled_output_does_not_write(self):
        cfg = {"mode": "modbus", "ip": "127.0.0.1", "port": self.port, "output_coil": 151, "output_enabled": False}
        link = PLCLink(cfg, log=lambda m: None)
        link.connect()
        link.set_logic(True)
        self.assertNotIn(151, FakeModbus.coils)
        self.assertEqual(link.output_voltage(), 24.0)     # logic signal still shown
        link.shutdown()

    def test_scale(self):
        self.assertAlmostEqual(scale(16000, 0, 32000, 0, 10), 5.0)


if __name__ == "__main__":
    unittest.main()
