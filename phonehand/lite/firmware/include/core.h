// Pure logic of the low-cost robot: kinematics, motion plans, servo packets, charger guard.
// No Arduino includes, so the same file is compiled and tested on a PC (phonehand/tests/test_lite.py).
// Numbers mirror phonehand/lite/params.py (the test compares them).
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <vector>

namespace core {

constexpr float L1 = 100.0f, L2 = 88.0f;
constexpr float R_MIN = 45.0f, R_MAX = L1 + L2 - 5.0f;
constexpr float Q1_MID = 230.0f, Q2_MID = -100.0f;
constexpr float STEPS_PER_DEG = 4096.0f / 360.0f;
constexpr float PARK_X = 88.0f, PARK_Y = -58.0f;
constexpr float BOX_X0 = -48.0f, BOX_X1 = 100.0f, BOX_Y0 = -70.0f, BOX_Y1 = 182.0f;  // pen may go here
constexpr float SPEED_DPS = 90.0f, SWIPE_DPS = 110.0f;   // joint speed limits of a plan
constexpr int TORQUE_LIMIT = 700;         // of 1000: a hand can stop the arm; enough speed left for the plans
constexpr int TICK_MS = 20;               // servo set-point period
constexpr int PEN_DOWN_MS = 110, PEN_UP_MS = 110, SETTLE_MS = 120;
constexpr int LIFT_LEAD_MS = 15;          // the pen leaves the glass this long after the command (thin phone; thick: ~50)
constexpr int MAX_HOLD_MS = 5000, MAX_SWIPE_MS = 4000;
constexpr float T_OFF_C = 42.0f, T_ON_C = 37.0f;
constexpr int LEASE_MIN = 30, CHARGE_MAX_MIN = 360;
constexpr float DEG = 57.29577951308232f;

struct Cal { int s1 = -1, s2 = 1; float z1 = 2048, z2 = 2048, sx = 106, sy = 90; };
struct Pt { float x, y; };
struct Joint { float q1, q2; };
struct Step { float x, y; bool down; };   // one TICK_MS

inline bool ik(float x, float y, const Cal &c, Joint &out) {
  if (!isfinite(x) || !isfinite(y)) return false;
  float dx = x - c.sx, dy = y - c.sy, r = sqrtf(dx * dx + dy * dy);
  if (r < R_MIN || r > R_MAX) return false;
  float ca = (L1 * L1 + r * r - L2 * L2) / (2 * L1 * r), cg = (L1 * L1 + L2 * L2 - r * r) / (2 * L1 * L2);
  ca = fminf(1, fmaxf(-1, ca)); cg = fminf(1, fmaxf(-1, cg));
  float d = atan2f(dy, dx) * DEG;
  if (d < 0) d += 360.0f;
  out.q1 = d + acosf(ca) * DEG;
  out.q2 = -(180.0f - acosf(cg) * DEG);
  return true;
}

inline Pt fk(const Joint &q, const Cal &c) {
  float a = q.q1 / DEG, b = (q.q1 + q.q2) / DEG;
  return {c.sx + L1 * cosf(a) + L2 * cosf(b), c.sy + L1 * sinf(a) + L2 * sinf(b)};
}

// Plans assume the elbow on its usual side.  A limp arm pushed straight, over, or fully folded would jump.
inline bool posture_ok(const Joint &q, const Cal &c) {
  Pt p = fk(q, c);
  Joint r;
  if (!ik(p.x, p.y, c, r)) return false;
  return fabsf(remainderf(r.q1 - q.q1, 360)) < 5 && fabsf(remainderf(r.q2 - q.q2, 360)) < 5;
}

inline bool allowed(float x, float y, const Cal &c) {
  Joint q;
  return x >= BOX_X0 && x <= BOX_X1 && y >= BOX_Y0 && y <= BOX_Y1 && ik(x, y, c, q);
}

inline int clamp_step(float s) { return s < 0 ? 0 : s > 4095 ? 4095 : (int)lroundf(s); }
inline void steps(const Joint &q, const Cal &c, int &p1, int &p2) {
  p1 = clamp_step(c.z1 + c.s1 * (q.q1 - Q1_MID) * STEPS_PER_DEG);
  p2 = clamp_step(c.z2 + c.s2 * (q.q2 - Q2_MID) * STEPS_PER_DEG);
}
inline Joint from_steps(int p1, int p2, const Cal &c) {
  return {Q1_MID + c.s1 * (p1 - c.z1) / STEPS_PER_DEG, Q2_MID + c.s2 * (p2 - c.z2) / STEPS_PER_DEG};
}

// ---------------------------------------------------------------- motion plans
inline float smooth(float s) { return s * s * s * (10 - 15 * s + 6 * s * s); }   // minimum jerk

// Travel with the pen up, joint-interpolated (never leaves the arm's reach); duration from the speed limit.
inline bool travel(Pt a, Pt b, const Cal &c, std::vector<Step> &out) {
  Joint qa, qb;
  if (!ik(a.x, a.y, c, qa) || !allowed(b.x, b.y, c) || !ik(b.x, b.y, c, qb)) return false;
  float dq = fmaxf(fabsf(qb.q1 - qa.q1), fabsf(qb.q2 - qa.q2));
  int n = (int)ceilf(1.875f * dq / SPEED_DPS * 1000 / TICK_MS);       // peak of minimum jerk = 1.875 x mean
  for (int i = 1; i <= n; i++) {
    float s = smooth((float)i / n);
    Pt p = fk({qa.q1 + (qb.q1 - qa.q1) * s, qa.q2 + (qb.q2 - qa.q2) * s}, c);
    out.push_back({p.x, p.y, false});
  }
  return true;
}
inline void dwell(Pt p, bool down, int ms, std::vector<Step> &out) {
  for (int t = 0; t < ms; t += TICK_MS) out.push_back({p.x, p.y, down});
}
inline int clampi(int v, int a, int b) { return v < a ? a : v > b ? b : v; }

inline bool plan_tap(Pt cur, Pt p, int hold_ms, const Cal &c, std::vector<Step> &out) {
  out.clear();
  if (!travel(cur, p, c, out)) { out.clear(); return false; }
  dwell(p, false, SETTLE_MS, out);
  dwell(p, true, PEN_DOWN_MS + clampi(hold_ms, 40, MAX_HOLD_MS), out);
  dwell(p, false, PEN_UP_MS, out);
  return true;
}
// flick = false: the pen comes to rest at b, then lifts (a drag: the page stays where it was put).
// flick = true: the pen leaves the glass at b while still moving (system "home" gesture, flinging a list).
inline bool plan_swipe(Pt cur, Pt a, Pt b, int ms, bool flick, const Cal &c, std::vector<Step> &out) {
  out.clear();
  float len = sqrtf((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));
  if (!(len >= 1.0f)) return false;
  float ux = (b.x - a.x) / len, uy = (b.y - a.y) / len, all = len;
  // the whole straight stroke must be reachable, not only its ends
  for (int i = 0; i <= 20; i++) if (!allowed(a.x + ux * len * i / 20, a.y + uy * len * i / 20, c)) return false;
  if (flick) while (all < len + 30 && allowed(a.x + ux * (all + 2), a.y + uy * (all + 2), c)) all += 2;
  float turn = 0;                                                    // steepest joint travel per unit of path
  Joint q0{}, q1{};
  ik(a.x, a.y, c, q0);
  for (int i = 1; i <= 40; i++, q0 = q1) {
    ik(a.x + ux * all * i / 40, a.y + uy * all * i / 40, c, q1);
    turn = fmaxf(turn, 40 * fmaxf(fabsf(q1.q1 - q0.q1), fabsf(q1.q2 - q0.q2)));
  }
  if (!travel(cur, a, c, out)) { out.clear(); return false; }
  dwell(a, false, SETTLE_MS, out);
  dwell(a, true, PEN_DOWN_MS, out);
  int n = clampi(ms, (int)(1.875f * turn / SWIPE_DPS * 1000) + TICK_MS, MAX_SWIPE_MS) / TICK_MS;
  for (int i = 1; i <= n; i++) {
    float s = all * smooth((float)i / n), ahead = all * smooth(fminf(1, i / (float)n + LIFT_LEAD_MS / (float)(n * TICK_MS)));
    out.push_back({a.x + ux * s, a.y + uy * s, !flick || ahead < len});
  }
  dwell({a.x + ux * all, a.y + uy * all}, false, PEN_UP_MS, out);
  return true;
}
inline bool plan_move(Pt cur, Pt p, const Cal &c, std::vector<Step> &out) {
  out.clear();
  return travel(cur, p, c, out);
}

// ---------------------------------------------------------------- Feetech STS packets
inline uint8_t checksum(const uint8_t *b, size_t n) { uint8_t s = 0; while (n--) s += *b++; return ~s; }
inline std::vector<uint8_t> packet(uint8_t id, uint8_t instr, const std::vector<uint8_t> &par) {
  std::vector<uint8_t> p{0xFF, 0xFF, id, (uint8_t)(par.size() + 2), instr};
  p.insert(p.end(), par.begin(), par.end());
  p.push_back(checksum(p.data() + 2, p.size() - 2));
  return p;
}
inline std::vector<uint8_t> sync_goal(int p1, int p2) {        // goal position, time 0, speed 0 (= as commanded)
  std::vector<uint8_t> d{42, 6};
  int v[2] = {p1, p2};
  for (int i = 0; i < 2; i++) {
    uint8_t w[7] = {(uint8_t)(i + 1), (uint8_t)(v[i] & 255), (uint8_t)(v[i] >> 8), 0, 0, 0, 0};
    d.insert(d.end(), w, w + 7);
  }
  return packet(0xFE, 0x83, d);
}
// Find a status packet of `id` carrying n data bytes.  An echo of our own request (some bus adapters return it)
// has a different length and is skipped.
inline bool parse_status(const uint8_t *b, size_t len, uint8_t id, size_t n, uint8_t *data, uint8_t &err) {
  for (size_t i = 0; i + 6 + n <= len; i++) {
    if (b[i] != 0xFF || b[i + 1] != 0xFF || b[i + 2] != id || b[i + 3] != n + 2) continue;
    if (checksum(b + i + 2, n + 3) != b[i + 5 + n]) continue;
    err = b[i + 4];
    for (size_t k = 0; k < n; k++) data[k] = b[i + 5 + k];
    return true;
  }
  return false;
}

// The servo goals of a whole plan, from where the servos are now: no jump anywhere.  Angles may be right and the
// steps still a full turn away (arm swung to the far right: the shoulder's range does not wrap around).
inline bool plan_smooth(const std::vector<Step> &v, int p1, int p2, const Cal &c) {
  constexpr int JUMP = 60;                                     // steps; a plan's fastest tick is about 25
  for (const Step &s : v) {
    Joint q;
    int a, b;
    if (!ik(s.x, s.y, c, q)) return false;
    steps(q, c, a, b);
    if (a - p1 > JUMP || p1 - a > JUMP || b - p2 > JUMP || p2 - b > JUMP) return false;
    p1 = a; p2 = b;
  }
  return true;
}

// The numbers of the last movements: a computer that lost the reply asks again, and nothing moves twice.
struct RecentIds {
  uint32_t v[8] = {0};
  int at = 0;
  bool seen(uint32_t id) const { for (uint32_t x : v) if (id && x == id) return true; return false; }
  void add(uint32_t id) { if (id) { v[at] = id; at = (at + 1) % 8; } }
};

// Who may move the arm.  A command started by a person gets a key (/resume); every movement shows it.  A stop, the
// next command and a power cut make the old key worthless, so a program left running can never start the arm again.
// `stops` tells a late or repeated request for a key that somebody pressed stop in the meantime.
struct Permit {
  uint32_t key = 0, stops = 0;
  bool ok(uint32_t k) const { return k && k == key; }
  void stop() { key = 0; stops++; }
  bool grant(uint32_t rnd, uint32_t seen_stops) {
    if (seen_stops != stops) return false;
    key = rnd | 1;
    return true;
  }
};

// ---------------------------------------------------------------- charger guard
// The computer decides WHEN to charge (it reads the battery level through the camera); this decides whether it
// is ALLOWED: never with a missing sensor or a hot phone, and only for the time asked for (a computer that no
// longer reads the battery does not renew the request).  A refused request is forgotten, not kept for later.
struct ChargeGuard {
  bool want = false, hot = false, paused = false;
  const char *why = "off";
  uint32_t asked = 0, began = 0, lease = 0, pausedAt = 0;
  static constexpr uint32_t PAUSE_MAX_MS = 15000;              // a computer that never resumes
  static bool sensor(float t) { return isfinite(t) && t > -20 && t < 100; }
  bool request(bool on, float temp_c, uint32_t now, int minutes) {
    if (on && !want) began = now;
    want = on;
    paused = false;
    why = "off";
    asked = now;
    lease = 60000u * (uint32_t)clampi(minutes, 1, CHARGE_MAX_MIN);
    bool ok = update(temp_c, now);
    if (!ok) want = false;
    return ok;
  }
  // off while the pen touches; neither the time asked for nor the 6 h start again
  bool pause(bool on, float temp_c, uint32_t now) {
    paused = on;
    pausedAt = now;
    return update(temp_c, now);
  }
  bool update(float temp_c, uint32_t now) {
    if (sensor(temp_c) && temp_c >= T_OFF_C) hot = true;
    if (sensor(temp_c) && temp_c <= T_ON_C) hot = false;
    if (!want) { if (!on_reason_kept()) why = "off"; return false; }
    if (now - asked > lease || now - began > 60000u * CHARGE_MAX_MIN) { want = false; why = "time is up"; return false; }
    if (!sensor(temp_c)) { want = false; why = "temperature sensor fault"; return false; }
    if (hot) { why = "too hot, cooling"; return false; }       // goes on by itself when cool, within the time asked for
    if (paused && now - pausedAt > PAUSE_MAX_MS) paused = false;
    if (paused) { why = "paused"; return false; }
    why = "charging";
    return true;
  }
  bool on_reason_kept() const { return why[0] == 't'; }        // show why it stopped until the next request
};
// 10 k NTC (B 3950) to GND with 10 k to 3V3, ratio = V / 3V3
inline float ntc_c(float ratio) {
  if (!(ratio > 0.02f && ratio < 0.98f)) return NAN;
  float r = ratio / (1 - ratio);
  return 1.0f / (1.0f / 298.15f + logf(r) / 3950.0f) - 273.15f;
}
}  // namespace core
