/*
 * esp32_turntable.ino — Spurious-Gold automated capture turntable
 * ----------------------------------------------------------------
 * An ESP32 joins the same WiFi hotspot as the laptop and runs a tiny HTTP
 * server. The laptop (web/turntable.py) relays "rotate 72 deg" commands here;
 * this sketch drives a CONTINUOUS-ROTATION servo (a modded SG90) by spinning
 * it for a calibrated time, then stopping. Exact angle does not matter —
 * the vision pipeline recovers each photo's pose from the ChArUco board.
 *
 * The ESP32 is NEVER called from the phone browser directly (that would be
 * blocked by mixed-content/CORS from the https page); only the laptop calls it,
 * so no CORS headers are needed here.
 *
 * Libraries (install via Arduino Library Manager):
 *   - ESP32Servo  (by Kevin Harrington / John K. Bennett)
 *   WiFi.h and WebServer.h ship with the ESP32 Arduino core.
 *
 * Wiring (see hardware/README.md):
 *   servo signal (orange) -> SERVO_PIN (GPIO13)
 *   servo Vcc    (red)    -> 5V  (VIN/5V pin or external 5V) -- NOT 3.3V
 *   servo GND    (brown)  -> ESP32 GND (+ external-supply GND if used)
 *
 * On boot it prints its IP to Serial (115200) — enter that IP once in the
 * phone app's "Turntable IP" field.
 */
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>

// ==== EDIT THESE for your hotspot (ESP32 is 2.4 GHz only) ====================
const char* WIFI_SSID = "YOUR_HOTSPOT_SSID";
const char* WIFI_PASS = "YOUR_HOTSPOT_PASSWORD";

// ==== servo wiring / tuning (calibrate once — see hardware/README.md) ========
const int SERVO_PIN = 13;      // signal -> GPIO13
int NEUTRAL_US = 1500;         // "stop" pulse. Trim via /neutral until it holds still.
int SPIN_US    = 1300;         // spin pulse. Below neutral = one direction; farther = faster.
int STEP_MS    = 900;          // ms of spin that turns the table ~72 deg UNDER LOAD.

Servo servo;
WebServer server(80);

void sendJson(int code, const String& body) {
  server.send(code, "application/json", body);
}

// Spin at `us` for `ms`, then return to neutral (stop). Blocks until settled,
// so the laptop's HTTP call only returns once the move is complete.
void doSpin(int us, int ms) {
  if (ms < 0) ms = 0;
  if (ms > 8000) ms = 8000;    // safety: never run away
  servo.writeMicroseconds(us);
  delay(ms);
  servo.writeMicroseconds(NEUTRAL_US);
  delay(120);                  // brief settle
}

void handleStatus() {
  String ip = WiFi.localIP().toString();
  sendJson(200, String("{\"ok\":true,\"dev\":\"turntable\",\"ip\":\"") + ip +
    "\",\"neutral_us\":" + NEUTRAL_US + ",\"spin_us\":" + SPIN_US +
    ",\"step_ms\":" + STEP_MS + "}");
}

// GET /rotate?deg=72  -> spin proportional time, then stop. Negative deg reverses.
void handleRotate() {
  float deg = server.hasArg("deg") ? server.arg("deg").toFloat() : 72.0f;
  int ms = (int)(fabs(deg) / 72.0f * STEP_MS);
  int us = (deg >= 0) ? SPIN_US : (2 * NEUTRAL_US - SPIN_US);   // mirror for reverse
  doSpin(us, ms);
  sendJson(200, String("{\"ok\":true,\"deg\":") + deg + ",\"ms\":" + ms + "}");
}

void handleStop() {
  servo.writeMicroseconds(NEUTRAL_US);
  sendJson(200, "{\"ok\":true}");
}

// GET /neutral?us=1500 -> live-trim the stop pulse (fixes creep after the pot mod).
void handleNeutral() {
  if (server.hasArg("us")) NEUTRAL_US = server.arg("us").toInt();
  servo.writeMicroseconds(NEUTRAL_US);
  sendJson(200, String("{\"ok\":true,\"neutral_us\":") + NEUTRAL_US + "}");
}

// GET /spin?us=1300&ms=500 -> raw manual pulse, for calibrating STEP_MS by eye.
void handleSpin() {
  int us = server.hasArg("us") ? server.arg("us").toInt() : SPIN_US;
  int ms = server.hasArg("ms") ? server.arg("ms").toInt() : STEP_MS;
  doSpin(us, ms);
  sendJson(200, String("{\"ok\":true,\"us\":") + us + ",\"ms\":" + ms + "}");
}

void setup() {
  Serial.begin(115200);
  delay(200);

  servo.setPeriodHertz(50);
  servo.attach(SERVO_PIN, 500, 2500);
  servo.writeMicroseconds(NEUTRAL_US);   // start stopped

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to ");
  Serial.println(WIFI_SSID);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print(">> Turntable IP: ");
    Serial.println(WiFi.localIP());
    Serial.println(">> Enter this IP in the phone app's 'Turntable IP' field.");
  } else {
    Serial.println("!! WiFi FAILED. Check WIFI_SSID/WIFI_PASS and that the hotspot is 2.4 GHz.");
  }

  server.on("/",        handleStatus);
  server.on("/status",  handleStatus);
  server.on("/rotate",  handleRotate);
  server.on("/stop",    handleStop);
  server.on("/neutral", handleNeutral);
  server.on("/spin",    handleSpin);
  server.begin();
  Serial.println("HTTP server up on :80  (/status /rotate /stop /neutral /spin)");
}

void loop() {
  server.handleClient();
}
