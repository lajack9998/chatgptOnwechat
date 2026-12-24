// C interface to core.h for the simulator and the tests (phonehand/lite/core.py builds it with g++).
#include "include/core.h"
using namespace core;
static Cal mk(const float *k) { Cal c; c.s1 = (int)k[0]; c.s2 = (int)k[1]; c.z1 = k[2]; c.z2 = k[3]; c.sx = k[4]; c.sy = k[5]; return c; }
extern "C" {
int c_ik(float x, float y, const float *k, float *q) { Joint j; if (!ik(x, y, mk(k), j)) return 0; q[0] = j.q1; q[1] = j.q2; return 1; }
void c_fk(float q1, float q2, const float *k, float *p) { Pt r = fk({q1, q2}, mk(k)); p[0] = r.x; p[1] = r.y; }
void c_steps(float q1, float q2, const float *k, int *p) { steps({q1, q2}, mk(k), p[0], p[1]); }
// kind 0 move, 1 tap, 2 swipe, 3 flick; out: x, y, down per tick; returns the number of ticks or -1
int c_plan(int kind, const float *cur, const float *a, const float *b, int ms, const float *k, float *out, int cap) {
  std::vector<Step> v;
  Cal c = mk(k);
  Pt p{cur[0], cur[1]}, pa{a[0], a[1]}, pb{b[0], b[1]};
  bool ok = kind == 0 ? plan_move(p, pa, c, v) : kind == 1 ? plan_tap(p, pa, ms, c, v) : plan_swipe(p, pa, pb, ms, kind == 3, c, v);
  if (!ok || (int)v.size() > cap) return -1;
  for (size_t i = 0; i < v.size(); i++) { out[3 * i] = v[i].x; out[3 * i + 1] = v[i].y; out[3 * i + 2] = v[i].down; }
  return (int)v.size();
}
int c_sync(int p1, int p2, uint8_t *o) { auto v = sync_goal(p1, p2); for (size_t i = 0; i < v.size(); i++) o[i] = v[i]; return (int)v.size(); }
int c_parse(const uint8_t *b, int n, int id, int want, uint8_t *d) { uint8_t e; return parse_status(b, n, id, want, d, e); }
float c_ntc(float r) { return ntc_c(r); }
ChargeGuard *c_guard() { return new ChargeGuard; }
void c_guard_free(ChargeGuard *g) { delete g; }
int c_guard_step(ChargeGuard *g, int want, float t, unsigned now, int min) { return want >= 0 ? g->request(want, t, now, min) : g->update(t, now); }
int c_guard_pause(ChargeGuard *g, int on, float t, unsigned now) { return g->pause(on, t, now); }
int c_smooth(const float *xy, int n, int p1, int p2, const float *k) {
  std::vector<Step> v;
  for (int i = 0; i < n; i++) v.push_back({xy[3 * i], xy[3 * i + 1], xy[3 * i + 2] > 0});
  return plan_smooth(v, p1, p2, mk(k));
}
Permit *c_permit() { return new Permit; }
void c_permit_free(Permit *p) { delete p; }
int c_permit_ok(Permit *p, unsigned k) { return p->ok(k); }
void c_permit_stop(Permit *p) { p->stop(); }
int c_permit_grant(Permit *p, unsigned rnd, unsigned stops) { return p->grant(rnd, stops); }
unsigned c_permit_get(Permit *p, int what) { return what ? p->stops : p->key; }
RecentIds *c_ids() { return new RecentIds; }
void c_ids_free(RecentIds *r) { delete r; }
int c_ids_seen(RecentIds *r, unsigned id) { return r->seen(id); }
void c_ids_add(RecentIds *r, unsigned id) { r->add(id); }
int c_posture(float q1, float q2, const float *k) { return posture_ok({q1, q2}, mk(k)); }
const char *c_guard_why(ChargeGuard *g) { return g->why; }
}
