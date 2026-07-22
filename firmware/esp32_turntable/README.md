# ESP32 turntable firmware

Drives the automated capture turntable. The ESP32 joins the laptop's WiFi
hotspot and exposes a tiny HTTP API; the laptop (`web/turntable.py`) relays
`rotate` commands to it while the phone browser runs the capture loop.

See [`../../hardware/README.md`](../../hardware/README.md) for wiring, the SG90
continuous-rotation mod, power, and calibration.

## Flashing

1. **Arduino IDE** → install the **ESP32 boards** package
   (Boards Manager URL: `https://espressif.github.io/arduino-esp32/package_esp32_index.json`).
2. **Library Manager** → install **ESP32Servo** (by Kevin Harrington / John K. Bennett).
   `WiFi.h` and `WebServer.h` come with the ESP32 core.
3. Open `esp32_turntable.ino` and edit the two lines near the top:
   ```cpp
   const char* WIFI_SSID = "YOUR_HOTSPOT_SSID";
   const char* WIFI_PASS = "YOUR_HOTSPOT_PASSWORD";
   ```
   > The ESP32 is **2.4 GHz only** — make sure your phone hotspot exposes a
   > 2.4 GHz band (on many phones the hotspot is 2.4 GHz by default).
4. Select your board (e.g. *ESP32 Dev Module*) and the right COM port, then **Upload**.
5. Open **Serial Monitor @ 115200**. On boot it prints:
   ```
   >> Turntable IP: 192.168.137.50
   ```
   Enter that IP once in the phone app's **Turntable IP** field (top of the
   Auto-capture card). It is remembered per phone and on the laptop.

## HTTP API (called by the laptop, not the phone)

| Route | Purpose |
|-------|---------|
| `GET /status` (or `/`) | Health/identify; returns current tuning as JSON. |
| `GET /rotate?deg=72` | Spin ~`deg` degrees, then stop. Blocks until settled. Negative reverses. |
| `GET /stop` | Force the servo to the neutral (stop) pulse. |
| `GET /neutral?us=1500` | Live-trim the stop pulse (fix creep after the pot mod). |
| `GET /spin?us=1300&ms=500` | Raw manual pulse — used to calibrate `STEP_MS`. |

Quick test from the laptop browser (replace the IP):
```
http://192.168.137.50/status
http://192.168.137.50/neutral?us=1500      # nudge until the table holds still
http://192.168.137.50/spin?us=1300&ms=500  # find the ms for ~1/5 of a turn
http://192.168.137.50/rotate?deg=72
```

## Tuning constants (in the sketch)

- `SERVO_PIN` — GPIO for the servo signal wire (default **13**).
- `NEUTRAL_US` — the "stop" pulse. After the continuous-rotation mod the true
  stop point is rarely exactly 1500 µs; trim with `/neutral?us=` until the table
  is still, then copy the value back here.
- `SPIN_US` — spin speed/direction (below neutral = one way; farther from
  neutral = faster).
- `STEP_MS` — how long to spin for ~72°, **measured under the real turntable
  load**. Precision is not important: the pipeline only warns if coverage is
  one-sided (azimuth gap > 150°), so "roughly a fifth of a turn, five times" is
  all you need.
