"""PLC link and the voltage logic.

Logic (like a sensor wired to the PLC):
  yellow roller touches the decision line  ->  PLC output coil ON  ->  output terminal HIGH (24 V DC)
  otherwise                                 ->  coil OFF            ->  0 V
Two output modes:
  pulse   one pulse of `pulse_ms` per hit (default)
  follow  the coil is ON for as long as the yellow roller is on the line

Optional analog channel: one register read every poll and scaled raw -> volts (raw_min..raw_max ->
v_min..v_max). The scaling depends on the PLC's analog module, so the owner sets it.

Modes: 'simulator' (no hardware, default) and 'modbus' (Inovance EC320, Modbus TCP).
Safety: M140 (conveyor) and M141 (feeder) are refused as output coils; the output only switches when
'PLC output enabled' is ticked and the PLC is connected.
"""
import collections
import socket
import struct
import threading
import time

PROTECTED_COILS = {140: "M140 conveyor", 141: "M141 feeder"}
EJECTOR_COILS = range(100, 140)


class ModbusError(Exception):
    pass


class ModbusTCPClient:
    """Small Modbus TCP client (FC01, FC03, FC04, FC05). No extra packages needed."""

    def __init__(self, host, port=502, unit_id=1, timeout=1.0):
        self.host, self.port, self.unit_id, self.timeout = host, int(port), int(unit_id), float(timeout)
        self.sock = None
        self._tid = 0
        self._lock = threading.Lock()

    def connect(self):
        self.close()
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None

    @property
    def connected(self):
        return self.sock is not None

    def _recv(self, n):
        data = b""
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                raise ModbusError("connection closed")
            data += chunk
        return data

    def _request(self, pdu):
        with self._lock:
            if not self.sock:
                raise ModbusError("not connected")
            self._tid = (self._tid + 1) & 0xFFFF
            mbap = struct.pack(">HHHB", self._tid, 0, len(pdu) + 1, self.unit_id)
            try:
                self.sock.sendall(mbap + pdu)
                head = self._recv(7)
                tid, _pid, length, _uid = struct.unpack(">HHHB", head)
                body = self._recv(length - 1)
            except (OSError, ModbusError) as exc:
                self.close()
                raise ModbusError(str(exc))
            if tid != self._tid:
                raise ModbusError("transaction id mismatch")
            if body[0] & 0x80:
                raise ModbusError(f"PLC exception code {body[1]} (function {body[0] & 0x7F})")
            return body

    def read_coils(self, addr, count=1):
        body = self._request(struct.pack(">BHH", 1, addr, count))
        bits = []
        for i in range(count):
            bits.append(bool(body[2 + i // 8] >> (i % 8) & 1))
        return bits

    def write_coil(self, addr, state):
        self._request(struct.pack(">BHH", 5, addr, 0xFF00 if state else 0x0000))

    def read_registers(self, addr, count=1, kind="holding"):
        fc = 3 if kind == "holding" else 4
        body = self._request(struct.pack(">BHH", fc, addr, count))
        return list(struct.unpack(">" + "H" * count, body[2:2 + 2 * count]))


class SimulatedPLC:
    """Stand-in for the PLC: keeps coil states; the analog channel follows the output like an RC filter."""

    def __init__(self):
        self.coils = {}
        self._analog = 0.0
        self._t = time.time()
        self.connected = True

    def connect(self):
        self.connected = True

    def close(self):
        self.connected = False

    def read_coils(self, addr, count=1):
        return [bool(self.coils.get(addr + i, False)) for i in range(count)]

    def write_coil(self, addr, state):
        self.coils[addr] = bool(state)

    def read_registers(self, addr, count=1, kind="holding"):
        now = time.time()
        dt, self._t = now - self._t, now
        target = 32000.0 if any(self.coils.values()) else 0.0
        k = min(1.0, dt / 0.05)
        self._analog += (target - self._analog) * k
        return [int(self._analog)] * count


def scale(raw, raw_min, raw_max, v_min, v_max):
    if raw_max == raw_min:
        return v_min
    if raw > 32767 and raw_min >= -32768 and raw_max <= 32767:   # signed 16-bit register
        raw -= 65536
    return v_min + (raw - raw_min) * (v_max - v_min) / (raw_max - raw_min)


class PLCLink:
    POLL_S = 0.05

    def __init__(self, cfg, log=print):
        self.cfg = cfg                      # the 'plc' section of config.json (dict, shared with the UI)
        self.log = log
        self.client = None
        self.commanded = False              # what we told the coil to be
        self.readback = None                # what the PLC reports (None = not read)
        self.analog_v = None
        self.status = "Disconnected"
        self.history = collections.deque(maxlen=600)   # (t, output_v, analog_v)
        self._stop = threading.Event()
        self._hist_lock = threading.Lock()
        self._pulse_gen = 0
        self.want_connected = False         # True after Connect: lost Modbus links are retried every 2 s
        self._next_retry = 0.0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    # ---- connection
    def connect(self):
        self.disconnect()
        self.want_connected = True
        return self._open()

    def _open(self):
        mode = self.cfg.get("mode", "simulator")
        try:
            if mode == "simulator":
                self.client = SimulatedPLC()
                self.status = "Simulator"
            else:
                c = ModbusTCPClient(self.cfg.get("ip", "192.168.1.88"), self.cfg.get("port", 502),
                                    self.cfg.get("unit_id", 1))
                c.connect()
                self.client = c
                self.status = f"Connected {c.host}:{c.port}"
            self.log(f"PLC: {self.status}")
            return True
        except Exception as exc:
            self.client = None
            self.status = f"Connect failed: {exc}"
            self.log(f"PLC: {self.status}")
            return False

    def disconnect(self):
        self.want_connected = False
        if self.client is not None:
            try:
                if self.commanded:
                    self._write(False)
            except Exception:
                pass
            self.client.close()
        self.client = None
        self.commanded = False
        self.readback = None
        self.status = "Disconnected"

    @property
    def connected(self):
        return self.client is not None and getattr(self.client, "connected", False)

    # ---- output
    def output_coil(self):
        try:
            v = self.cfg.get("output_coil")
            return None if v in (None, "") else int(v)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def check_coil(addr):
        """Text of why a coil may not be used, or '' when it is fine."""
        if addr is None:
            return "no output coil set"
        if addr in PROTECTED_COILS:
            return f"{PROTECTED_COILS[addr]} can never be used as the test output"
        if not 0 <= addr <= 65535:
            return "address out of range"
        return ""

    def _write(self, state):
        addr = self.output_coil()
        if self.check_coil(addr) or not self.connected:
            self.commanded = bool(state)      # still shown in the voltage panel as the logic signal
            return False
        try:
            self.client.write_coil(addr, bool(state))
            self.commanded = bool(state)
            return True
        except Exception as exc:
            self.status = f"Write failed: {exc}"
            self.log(f"PLC: {self.status}")
            return False

    def _enabled(self):
        return bool(self.cfg.get("output_enabled", False))

    def set_logic(self, state):
        """Logic signal without driving the PLC (output disabled): the panel still shows 0 / 24 V."""
        with self._lock:
            if self._enabled():
                self._write(state)
            else:
                self.commanded = bool(state)

    def on_hit(self):
        if self.cfg.get("output_mode", "pulse") != "pulse":
            return
        self._pulse_gen += 1
        gen = self._pulse_gen
        self.set_logic(True)

        def off():
            time.sleep(max(5, int(self.cfg.get("pulse_ms", 200))) / 1000.0)
            if gen == self._pulse_gen:
                self.set_logic(False)
        threading.Thread(target=off, daemon=True).start()

    def on_touch_state(self, touching):
        if self.cfg.get("output_mode", "pulse") == "follow" and touching != self.commanded:
            self.set_logic(touching)

    def output_state(self):
        return self.readback if self.readback is not None else self.commanded

    def output_voltage(self):
        return float(self.cfg.get("high_v", 24.0)) if self.output_state() else 0.0

    # ---- polling
    def _poll_loop(self):
        while not self._stop.is_set():
            t = time.time()
            client = self.client
            if client is not None and self.connected:
                addr = self.output_coil()
                if addr is not None and self._enabled() and not self.check_coil(addr):
                    try:
                        self.readback = client.read_coils(addr, 1)[0]
                    except Exception as exc:
                        self.readback = None
                        self.status = f"Read failed: {exc}"
                else:
                    self.readback = None
                a = self.cfg.get("analog", {})
                if a.get("enabled"):
                    try:
                        raw = client.read_registers(int(a.get("address", 0)), 1, a.get("kind", "holding"))[0]
                        self.analog_v = scale(raw, float(a.get("raw_min", 0)), float(a.get("raw_max", 32000)),
                                              float(a.get("v_min", 0)), float(a.get("v_max", 10)))
                    except Exception as exc:
                        self.analog_v = None
                        self.status = f"Analog read failed: {exc}"
                else:
                    self.analog_v = None
            else:
                self.readback = None
                self.analog_v = None
                if self.want_connected and t >= self._next_retry:
                    self._next_retry = t + 2.0
                    if client is not None:
                        client.close()
                    self.client = None
                    self._open()
            with self._hist_lock:
                self.history.append((t, self.output_voltage(), self.analog_v))
            time.sleep(self.POLL_S)

    def history_snapshot(self):
        with self._hist_lock:
            return list(self.history)

    def shutdown(self):
        self._stop.set()
        self.disconnect()
