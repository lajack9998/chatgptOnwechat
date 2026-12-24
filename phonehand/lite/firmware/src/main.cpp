// Low-cost PhoneHand controller: camera, two bus servos, pen lift, wireless charger switch, small HTTP API.
// The big model does not run here (it cannot); the computer asks for a picture and sends back one action.
#include <Arduino.h>
#include <ArduinoJson.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include <WebServer.h>
#include <WiFi.h>
#include "core.h"
#include "esp_camera.h"
#include "esp_task_wdt.h"
#include "pins.h"
#include "secrets.h"
#include "touch_page.h"

static_assert(sizeof(TOKEN) > 16, "set a TOKEN of at least 16 characters in secrets.h");

using namespace core;
static WebServer srv(80);
static Preferences prefs;
static Cal cal;
static int penUpUs = 1900, penDownUs = 1100;      // lift servo pulses, set once at assembly (/config)
static ChargeGuard guard_;
static float tempC = NAN;
static bool charging = false, camOk = false;

// ---- motion state, shared between the web server (loop) and the motion task
static SemaphoreHandle_t mtx;                     // guards everything below and the servo bus
static std::vector<Step> plan;
static size_t planAt = 0;
static bool busy = false, armed = false, penDown = false, touched = false;
static Permit permit;
// survives a crash or watchdog reset, so that a program goes on after one; not a power cut or a brown-out
RTC_NOINIT_ATTR static uint32_t rtcKey, rtcCheck;
static int pos1 = -1, pos2 = -1, lagTicks = 0;
static float volts = 0;
static String fault;

struct Lock { Lock() { xSemaphoreTake(mtx, portMAX_DELAY); } ~Lock() { xSemaphoreGive(mtx); } };

static void pen(bool down) {
  penDown = down;
  ledcWrite(4, (uint32_t)((down ? penDownUs : penUpUs) * 16384ull / 20000));     // 50 Hz, 14 bit
}

// ---- servo bus
static void busSend(const std::vector<uint8_t> &p) {
  while (Serial1.available()) Serial1.read();
  Serial1.write(p.data(), p.size());
  Serial1.flush();
}
static bool busGet(uint8_t id, uint8_t addr, uint8_t count, uint8_t *d) {      // count <= 8
  busSend(packet(id, 0x02, {addr, count}));
  uint8_t b[40], err = 0;
  size_t n = 0;
  uint32_t t0 = millis();
  while (millis() - t0 < 6 && n < sizeof b) {
    if (Serial1.available()) b[n++] = Serial1.read();
    if (n >= 6u + count && parse_status(b, n, id, count, d, err)) return true;
  }
  return false;
}
static bool busRead(uint8_t id) {                 // position, speed, load, voltage, temperature: 8 bytes from 56
  uint8_t d[8];
  if (!busGet(id, 56, 8, d)) return false;
  (id == 1 ? pos1 : pos2) = d[0] | (d[1] << 8);
  volts = d[6] / 10.0f;
  return true;
}
static void busWrite(uint8_t id, std::vector<uint8_t> addrAndData) {
  busSend(packet(id, 0x03, addrAndData));
  delay(2);
}
static bool relax() {                              // torque off; true once both servos say so
  armed = false;
  bool ok = true;
  for (uint8_t id : {1, 2}) {
    uint8_t on = 1;
    for (int i = 0; i < 3 && on; i++) {
      busWrite(id, {40, 0});
      if (!busGet(id, 40, 1, &on)) on = 1;
    }
    ok &= !on;
  }
  return ok;
}
static bool arm_() {                               // torque on, holding exactly where the arm is now
  // every time: a servo that lost power for a moment has forgotten the limit
  if (!busRead(1) || !busRead(2)) return false;
  for (uint8_t id : {1, 2}) busWrite(id, {48, TORQUE_LIMIT & 255, TORQUE_LIMIT >> 8});
  busSend(sync_goal(pos1, pos2));
  delay(2);
  for (uint8_t id : {1, 2}) busWrite(id, {40, 1});
  return armed = true;
}
static void keep() { rtcKey = permit.key; rtcCheck = ~permit.key; }
// let go because of a problem; the reason to report: a servo that keeps its torque is the worse news
// Then no program goes on either: nothing may switch the torque on again while somebody cuts the power.
static const char *letGo(const char *why) {
  if (relax()) return why;
  permit.stop();
  keep();
  return "servos did not let go";
}
static void chargeTick() {
  charging = guard_.update(tempC, millis());
  digitalWrite(PIN_CHARGE, charging);
}
static Pt here() { return fk(from_steps(pos1, pos2, cal), cal); }

static void motionTask(void *) {
  TickType_t t = xTaskGetTickCount();
  for (;;) {
    vTaskDelayUntil(&t, pdMS_TO_TICKS(TICK_MS));
    Lock l;
    if (!busy) continue;
    if (planAt >= plan.size()) { pen(false); busy = false; continue; }
    const Step s = plan[planAt++];
    Joint q;
    if (!ik(s.x, s.y, cal, q)) { pen(false); busy = false; fault = "unreachable point in plan"; continue; }
    int p1, p2;
    steps(q, cal, p1, p2);
    busSend(sync_goal(p1, p2));
    if (s.down != penDown) pen(s.down);
    touched |= s.down;
    // blocked arm (a hand, a cable): let go instead of pushing
    bool ok = busRead(1) && busRead(2);
    bool lag = !ok || abs(pos1 - p1) > 170 || abs(pos2 - p2) > 170;               // 15 deg, or bus silent
    lagTicks = lag ? lagTicks + 1 : 0;
    if (lagTicks > 15) {
      pen(false);
      busy = false;
      lagTicks = 0;
      fault = letGo(ok ? "arm blocked, released" : "servo bus lost");
    }
  }
}

// ---- HTTP
static void reply(int code, const JsonDocument &d) {
  String s;
  serializeJson(d, s);
  srv.send(code, "application/json", s);
}
static void fail(int code, const String &why) {
  JsonDocument d;
  d["ok"] = false;
  d["error"] = why;
  reply(code, d);
}
static bool auth() {
  const String t = srv.header("X-Token");
  const char *want = TOKEN;
  size_t n = strlen(want);
  uint8_t diff = t.length() != n;
  for (size_t i = 0; i < n; i++) diff |= (i < t.length() ? t[i] : 0) ^ want[i];
  if (diff) { delay(300); srv.send(401, "text/plain", "wrong token"); return false; }
  return true;
}
static bool body(JsonDocument &d) {
  if (deserializeJson(d, srv.arg("plain")) || !d.is<JsonObject>()) { fail(400, "bad JSON"); return false; }
  return true;
}
static bool nums(const JsonDocument &d, std::initializer_list<const char *> ks) {
  for (auto k : ks) if (!d[k].is<float>()) { fail(400, String("missing number: ") + k); return false; }
  return true;
}
static uint32_t bootId;
static RecentIds ids;                              // the computer asks again when a reply got lost: never move twice
template <class F> static void start(const JsonDocument &ask, F make) {     // plan from the arm's real position, then hand it to the task
  Lock l;
  for (const char *k : {"id", "boot", "key"})
    if (!ask[k].isNull() && !ask[k].is<uint32_t>()) return fail(400, String("not a whole number: ") + k);
  uint32_t id = ask["id"] | 0u;
  if ((ask["boot"] | bootId) != bootId) return fail(409, "board restarted");
  if (!permit.ok(ask["key"] | 0u)) return fail(409, "stopped");
  if (ids.seen(id)) {
    JsonDocument d;
    d["ok"] = true;
    d["ms"] = busy ? (plan.size() - planAt) * TICK_MS : 0;
    return reply(200, d);
  }
  if (busy) return fail(409, "busy");
  fault = "";
  if (!arm_()) { fault = letGo("no answer from the arm servos"); return fail(503, fault); }
  if (!busRead(1) || !busRead(2)) { fault = letGo("servo bus lost"); return fail(503, fault); }
  if (!posture_ok(from_steps(pos1, pos2, cal), cal)) {
    return fail(409, letGo("arm folded or bent the wrong way"));
  }
  std::vector<Step> p;
  if (!make(here(), p)) return fail(422, "target out of reach");
  if (!plan_smooth(p, pos1, pos2, cal)) {
    return fail(409, letGo("arm folded or bent the wrong way"));
  }
  plan.swap(p);
  planAt = 0;
  lagTicks = 0;
  busy = true;
  touched = false;
  ids.add(id);
  JsonDocument d;
  d["ok"] = true;
  d["ms"] = plan.size() * TICK_MS;
  reply(200, d);
}
static void hStatus() {
  if (!auth()) return;
  JsonDocument d;
  {
    Lock l;
    if (!busy) { bool a = busRead(1), b = busRead(2); d["servos"] = a && b; } else d["servos"] = true;
    Pt p = here();
    d["busy"] = busy; d["armed"] = armed; d["pen_down"] = penDown;
    d["p1"] = pos1; d["p2"] = pos2; d["x"] = p.x; d["y"] = p.y;
    d["volts"] = volts; d["fault"] = fault; d["boot"] = bootId; d["touched"] = touched;
    d["key"] = permit.key; d["stops"] = permit.stops;
  }
  d["ok"] = true;
  d["charging"] = charging; d["charge_state"] = guard_.why;
  if (isfinite(tempC)) d["temp_c"] = tempC;
  d["camera"] = camOk;
  d["uptime_s"] = millis() / 1000;
  reply(200, d);
}
static void hFrame() {
  if (!auth()) return;
  if (!camOk) return fail(503, "camera not found");
  for (int i = 0; i < 2; i++) {                    // the first buffer was filled earlier: drop it
    camera_fb_t *old = esp_camera_fb_get();
    if (!old) return fail(503, "no picture");
    esp_camera_fb_return(old);
    feedLoopWDT();
  }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return fail(503, "no picture");
  srv.setContentLength(fb->len);
  srv.send(200, "image/jpeg", "");
  WiFiClient c = srv.client();
  uint32_t t0 = millis();
  for (size_t at = 0; at < fb->len && millis() - t0 < 15000;) {       // in pieces: the charger guard keeps running
    size_t n = c.write(fb->buf + at, min<size_t>(1400, fb->len - at));
    if (!n) break;
    at += n;
    feedLoopWDT();
    chargeTick();
  }
  if (millis() - t0 >= 15000) c.stop();
  esp_camera_fb_return(fb);
}
static void hTap() {
  JsonDocument d;
  if (!auth() || !body(d) || !nums(d, {"x", "y"})) return;
  Pt p{d["x"], d["y"]};
  int ms = d["ms"] | 60;
  start(d, [&](Pt c, std::vector<Step> &o) { return plan_tap(c, p, ms, cal, o); });
}
static void hSwipe() {
  JsonDocument d;
  if (!auth() || !body(d) || !nums(d, {"x", "y", "x2", "y2"})) return;
  Pt a{d["x"], d["y"]}, b{d["x2"], d["y2"]};
  int ms = d["ms"] | 300;
  bool flick = d["flick"] | false;
  start(d, [&](Pt c, std::vector<Step> &o) { return plan_swipe(c, a, b, ms, flick, cal, o); });
}
static void hMove() {
  JsonDocument d;
  if (!auth() || !body(d) || !nums(d, {"x", "y"})) return;
  Pt p{d["x"], d["y"]};
  start(d, [&](Pt c, std::vector<Step> &o) { return plan_move(c, p, cal, o); });
}
static void hPark() {
  JsonDocument d;
  if (!auth() || !body(d)) return;
  start(d, [&](Pt c, std::vector<Step> &o) { return plan_move(c, {PARK_X, PARK_Y}, cal, o); });
}
static void hStop() {                              // pen up first, then let the arm go limp; the coil goes off too
  if (!auth()) return;
  Lock l;
  permit.stop();
  keep();
  fault = "stopped";
  pen(false);
  busy = false;
  bool limp = relax();
  charging = guard_.request(false, tempC, millis(), 1);
  digitalWrite(PIN_CHARGE, charging);
  if (!limp) return fail(503, "servos did not let go");
  JsonDocument d;
  d["ok"] = true;
  reply(200, d);
}
static void hResume() {                            // a person started a new command: it gets the key
  JsonDocument d;
  if (!auth() || !body(d)) return;
  if (!d["stops"].is<uint32_t>() || !d["boot"].is<uint32_t>()) return fail(400, "missing number: stops, boot");
  Lock l;
  if (d["boot"].as<uint32_t>() != bootId || !permit.grant(esp_random(), d["stops"].as<uint32_t>())) return fail(409, "stopped");
  keep();
  if (busy) { pen(false); busy = false; }          // the older program's movement ends here
  fault = "";
  JsonDocument r;
  r["ok"] = true;
  r["key"] = permit.key;
  reply(200, r);
}
static void hCharge() {
  JsonDocument d;
  if (!auth() || !body(d)) return;
  // a program shows its key; a person's `charge on` has none
  if (!d["key"].isNull() && !permit.ok(d["key"] | 0u) && !(d["on"].is<bool>() && !d["on"].as<bool>())) return fail(409, "stopped");
  JsonDocument r;
  if (d["pause"].is<bool>()) {                     // off while the pen touches the screen
    charging = guard_.pause(d["pause"], tempC, millis());
    digitalWrite(PIN_CHARGE, charging);
    r["ok"] = true;
    r["charging"] = charging;
    r["charge_state"] = guard_.why;
    return reply(200, r);
  }
  if (!d["on"].is<bool>()) return fail(400, "missing: on");
  bool on = d["on"];
  charging = guard_.request(on, tempC, millis(), d["minutes"] | LEASE_MIN);
  digitalWrite(PIN_CHARGE, charging);
  r["ok"] = charging == on;
  r["charging"] = charging;
  r["charge_state"] = guard_.why;
  reply(200, r);
}
static void hConfig() {
  JsonDocument d;
  if (!auth() || !body(d)) return;
  Lock l;
  if (!d["key"].isNull() && !permit.ok(d["key"] | 0u)) return fail(409, "stopped");
  if (busy) return fail(409, "busy");
  Cal c = cal;
  c.s1 = d["s1"] | c.s1; c.s2 = d["s2"] | c.s2; c.z1 = d["z1"] | c.z1; c.z2 = d["z2"] | c.z2;
  c.sx = d["sx"] | c.sx; c.sy = d["sy"] | c.sy;
  if (abs(c.s1) != 1 || abs(c.s2) != 1 || !isfinite(c.z1 + c.z2) || fabsf(c.sx - 106) > 15 || fabsf(c.sy - 90) > 15)
    return fail(422, "calibration out of range");
  cal = c;
  penUpUs = clampi(d["pen_up_us"] | penUpUs, 600, 2400);
  penDownUs = clampi(d["pen_down_us"] | penDownUs, 600, 2400);
  prefs.putBytes("cal", &cal, sizeof cal);
  prefs.putInt("up", penUpUs);
  prefs.putInt("down", penDownUs);
  pen(false);
  if (d["centre_servos"] | false) {                // arm held in the middle pose: make this step 2048
    relax();
    for (uint8_t id : {1, 2}) { busWrite(id, {40, 128}); delay(20); }
    relax();
    if (!busRead(1) || !busRead(2) || abs(pos1 - 2048) > 30 || abs(pos2 - 2048) > 30)
      return fail(503, "servos did not take the middle position");
    cal.z1 = cal.z2 = 2048;                        // the old zeros belonged to the old middle
    prefs.putBytes("cal", &cal, sizeof cal);
  }
  JsonDocument r;
  r["ok"] = true;
  reply(200, r);
}

// New bus servos all answer to number 1.  Connect ONE servo, then give it its number (stored in the servo).
static void hServoId() {
  JsonDocument d;
  if (!auth() || !body(d)) return;
  int from = d["from"] | 0, to = d["to"] | 0;
  if (from < 1 || from > 2 || to < 1 || to > 2) return fail(422, "numbers are 1 (shoulder) and 2 (elbow)");
  Lock l;
  if (busy) return fail(409, "busy");
  relax();
  if (!busRead(from)) return fail(503, "no servo with that number");
  if (from != to) {
    if (busRead(to)) return fail(409, "both numbers answer: connect only one servo");
    busWrite(from, {55, 0});                        // unlock the settings, new number, lock
    busWrite(from, {5, (uint8_t)to});
    delay(20);
    busWrite(to, {55, 1});
    delay(20);
  }
  JsonDocument r;
  r["ok"] = busRead(to);
  reply(200, r);
}

static bool camera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;                   // the pen uses channel 4 / timer 2
  c.pin_d0 = CAM_Y2; c.pin_d1 = CAM_Y3; c.pin_d2 = CAM_Y4; c.pin_d3 = CAM_Y5;
  c.pin_d4 = CAM_Y6; c.pin_d5 = CAM_Y7; c.pin_d6 = CAM_Y8; c.pin_d7 = CAM_Y9;
  c.pin_xclk = CAM_XCLK; c.pin_pclk = CAM_PCLK; c.pin_vsync = CAM_VSYNC; c.pin_href = CAM_HREF;
  c.pin_sccb_sda = CAM_SIOD; c.pin_sccb_scl = CAM_SIOC; c.pin_pwdn = -1; c.pin_reset = -1;
  c.xclk_freq_hz = 20000000; c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_QSXGA; c.jpeg_quality = 10; c.fb_count = 2;            // 2592 x 1944 with an OV5640
  c.fb_location = CAMERA_FB_IN_PSRAM; c.grab_mode = CAMERA_GRAB_LATEST;
  return esp_camera_init(&c) == ESP_OK;
}

void setup() {
  pinMode(PIN_CHARGE, OUTPUT);
  digitalWrite(PIN_CHARGE, LOW);
  Serial.begin(115200);
  mtx = xSemaphoreCreateMutex();
  prefs.begin("phonehand");
  if (prefs.getBytesLength("cal") == sizeof cal) prefs.getBytes("cal", &cal, sizeof cal);
  penUpUs = prefs.getInt("up", penUpUs);
  penDownUs = prefs.getInt("down", penDownUs);
  ledcSetup(4, 50, 14);
  ledcAttachPin(PIN_PEN, 4);
  pen(false);
  Serial1.begin(1000000, SERIAL_8N1, PIN_BUS_RX, PIN_BUS_TX);
  camOk = camera();
  WiFi.mode(WIFI_STA);
  esp_reset_reason_t why = esp_reset_reason();
  bool crash = why == ESP_RST_PANIC || why == ESP_RST_TASK_WDT || why == ESP_RST_INT_WDT || why == ESP_RST_WDT || why == ESP_RST_SW;
  if (crash && rtcCheck == ~rtcKey) permit.key = rtcKey;                         // otherwise nobody may move the arm yet
  keep();                                          // any other reset wipes the stored key for good
  bootId = esp_random() | 1;                       // real randomness needs the radio
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  const char *keys[] = {"X-Token"};
  srv.collectHeaders(keys, 1);
  srv.on("/status", HTTP_GET, hStatus);
  srv.on("/frame.jpg", HTTP_GET, hFrame);
  srv.on("/tap", HTTP_POST, hTap);
  srv.on("/swipe", HTTP_POST, hSwipe);
  srv.on("/move", HTTP_POST, hMove);
  srv.on("/park", HTTP_POST, hPark);
  srv.on("/stop", HTTP_POST, hStop);
  srv.on("/resume", HTTP_POST, hResume);
  srv.on("/charge", HTTP_POST, hCharge);
  srv.on("/config", HTTP_POST, hConfig);
  srv.on("/servo_id", HTTP_POST, hServoId);
  srv.on("/touch", HTTP_GET, [] { srv.send_P(200, "text/html; charset=utf-8", TOUCH_PAGE); });   // opened on the phone
  srv.begin();
  esp_task_wdt_init(15, true);                     // longer than the slowest single wait (camera 4 s, network 10 s)
  enableLoopWDT();                                 // a hung web server reboots the board: charger off
  xTaskCreatePinnedToCore(motionTask, "motion", 6144, nullptr, 5, nullptr, 1);
}

void loop() {
  srv.handleClient();
  static uint32_t t1 = 0;
  static bool up = false;
  if (millis() - t1 < 500) { delay(1); return; }
  t1 = millis();
  bool now = WiFi.status() == WL_CONNECTED;        // the Arduino core reconnects by itself
  if (now && !up) {
    MDNS.begin("phonehand");
    Serial.printf("ready: http://%s  (http://phonehand.local)\n", WiFi.localIP().toString().c_str());
  }
  up = now;
  float t = ntc_c(analogReadMilliVolts(PIN_NTC) / 3300.0f);
  tempC = isfinite(t) && isfinite(tempC) ? 0.7f * tempC + 0.3f * t : t;
  chargeTick();
}
