# 21 Grade Cashew Sorting - Conveyor Timing Tester

A desktop test tool for the chain conveyor. All rollers are blue except one yellow roller. Every time
the yellow roller touches the **decision line** in the camera view, the time is logged. The time
between two touches is one full chain cycle, so the log shows whether the conveyor timing changes.
Each touch also drives the PLC logic (output coil -> 24 V), shown in the voltage panel.

## Start

- Windows: double-click `run.bat`. It installs opencv-python, numpy and pillow the first time.
- Linux (grader PC with the HIFLY camera): `./run.sh` or `python3 main.py`.

The app opens on the **simulator** source (a synthetic conveyor) with the **simulator** PLC, so you can
try it without any hardware.

## Screen

| Area | What it does |
|---|---|
| Camera view | Live picture with the decision line. Drag the line ends to move it. Shift+drag draws a new line. Right-click on the yellow roller to learn its colour. |
| Status strip | Yellow LED and "YELLOW ROLLER ON THE LINE" while it touches; yellow % and blue % on the line; fps. |
| PLC OUTPUT VOLTAGE | 0 V / 24 V readout of the output coil, plus a 10 s scope trace (green = digital output, orange = analog input, yellow dashes = touches). |
| Cycle Log tab | One row per touch: time, cycle (s), difference from the previous cycle (ms), deviation % and OK / SLOW / FAST. Stats: average, min, max, spread, std dev. |
| Decision Line tab | Line thickness, yellow colour range, touch / release thresholds, hold-off. |
| PLC / Voltage tab | Simulator or Modbus TCP (Inovance EC320, default 192.168.1.88:502), output coil, pulse / follow mode, optional analog register with scaling. |
| Camera tab | Simulator, Aravis (HIFLY MV518UC, Linux), OpenCV camera index (Windows / USB) or a video file. |

## How a cycle is judged

- **Cycle** = this touch time - previous touch time.
- **Reference** = the nominal cycle you enter, or (0 = auto) the average of the last N cycles.
- **Dev %** = (cycle - reference) / reference x 100. Within the tolerance -> **OK**, longer -> **SLOW**, shorter -> **FAST**.
- Timing resolution is one camera frame (about 14 ms at 70 fps).

Every touch is written to `logs/cycle_log_YYYYMMDD.csv`. "Export session CSV" saves the current session only.

## PLC logic and voltage

```
yellow roller touches the line -> output coil ON  -> output terminal 24 V
otherwise                      -> output coil OFF -> 0 V
```
- **pulse** mode: one pulse (Pulse length ms) per touch. **follow** mode: ON while the roller is on the line.
- The output always starts **disabled**. While disabled, the panel shows the logic voltage only; nothing is written to the PLC.
- M140 (conveyor) and M141 (feeder) are refused. M100-M139 are ejector valves: the app warns before enabling.
- The voltage shows "PLC readback" when the coil state is read back from the PLC, so you can see the real output.
- Analog: tick "Read analog register", set the register and the scaling for your analog module
  (the 0-32000 -> 0-10 V default is only a placeholder).

## Settings

Everything is saved in `config.json` next to `main.py` (the PLC output is never saved as enabled).

## Tests

`python -m unittest discover -s tests` (no camera, no real PLC; uses a fake Modbus server).
