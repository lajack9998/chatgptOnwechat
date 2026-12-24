"""The firmware's own logic (firmware/include/core.h), compiled for this computer, so the simulator and the tests
run the code that runs on the ESP32.  Needs a C++ compiler (g++ or clang++); the real robot does not."""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import shutil
import subprocess
import tempfile
from typing import List, Optional, Tuple

import numpy as np

from . import params as L
from .kin import Cal

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "firmware")
_lib = None


def lib():
    global _lib
    if _lib is None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            raise RuntimeError("the low-cost simulator needs g++ or clang++ (the real robot does not)")
        src = [os.path.join(DIR, "core_c.cpp"), os.path.join(DIR, "include", "core.h")]
        key = hashlib.sha256(b"".join(open(s, "rb").read() for s in src)).hexdigest()[:16]
        d = tempfile.mkdtemp(prefix="phonehand_core_")               # private to this process
        so = os.path.join(d, f"core_{key}.so")
        subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", so, src[0]], check=True)
        _lib = C.CDLL(so)
        shutil.rmtree(d, ignore_errors=True)                         # stays mapped
        _lib.c_ntc.restype = C.c_float
        _lib.c_ntc.argtypes = [C.c_float]
        _lib.c_guard.restype = C.c_void_p
        _lib.c_guard_free.argtypes = [C.c_void_p]
        _lib.c_guard_step.argtypes = [C.c_void_p, C.c_int, C.c_float, C.c_uint, C.c_int]
        _lib.c_permit.restype = C.c_void_p
        _lib.c_permit_free.argtypes = _lib.c_permit_stop.argtypes = [C.c_void_p]
        _lib.c_permit_ok.argtypes = [C.c_void_p, C.c_uint]
        _lib.c_permit_grant.argtypes = [C.c_void_p, C.c_uint, C.c_uint]
        _lib.c_permit_get.argtypes, _lib.c_permit_get.restype = [C.c_void_p, C.c_int], C.c_uint
        _lib.c_ids.restype = C.c_void_p
        _lib.c_ids_free.argtypes = [C.c_void_p]
        _lib.c_ids_seen.argtypes = _lib.c_ids_add.argtypes = [C.c_void_p, C.c_uint]
        _lib.c_guard_pause.argtypes = [C.c_void_p, C.c_int, C.c_float, C.c_uint]
        _lib.c_guard_why.argtypes = [C.c_void_p]
        _lib.c_guard_why.restype = C.c_char_p
    return _lib


def _f(*v):
    return (C.c_float * len(v))(*v)


def cal_arr(c: Cal):
    return _f(c.s1, c.s2, c.z1, c.z2, c.sx, c.sy)


def ik(x: float, y: float, c: Cal) -> Optional[Tuple[float, float]]:
    q = _f(0, 0)
    return (q[0], q[1]) if lib().c_ik(C.c_float(x), C.c_float(y), cal_arr(c), q) else None


def fk(q1: float, q2: float, c: Cal) -> Tuple[float, float]:
    p = _f(0, 0)
    lib().c_fk(C.c_float(q1), C.c_float(q2), cal_arr(c), p)
    return p[0], p[1]


def steps(q1: float, q2: float, c: Cal) -> Tuple[int, int]:
    p = (C.c_int * 2)()
    lib().c_steps(C.c_float(q1), C.c_float(q2), cal_arr(c), p)
    return p[0], p[1]


def plan(kind: str, cur, a, b=(0, 0), ms: int = 60, c: Optional[Cal] = None) -> Optional[np.ndarray]:
    """kind: move | tap | swipe | flick -> array (ticks, 3): x, y, pen down; None = refused."""
    cap = 2000
    out = (C.c_float * (3 * cap))()
    n = lib().c_plan(["move", "tap", "swipe", "flick"].index(kind), _f(*cur), _f(*a), _f(*b), int(ms),
                     cal_arr(c or Cal()), out, cap)
    return None if n < 0 else np.ctypeslib.as_array(out)[:3 * n].reshape(-1, 3).copy()


def posture_ok(q1: float, q2: float, c: Cal) -> bool:
    return bool(lib().c_posture(C.c_float(q1), C.c_float(q2), cal_arr(c)))


def plan_smooth(p: np.ndarray, p1: int, p2: int, c: Cal) -> bool:
    """The check before a plan is started: no jump of the servo goals, seen from the servos' present steps."""
    a = np.ascontiguousarray(p, dtype=np.float32)
    return bool(lib().c_smooth(a.ctypes.data_as(C.POINTER(C.c_float)), len(a), int(p1), int(p2), cal_arr(c)))


def sync_goal(p1: int, p2: int) -> bytes:
    b = (C.c_uint8 * 64)()
    return bytes(b[:lib().c_sync(p1, p2, b)])


def parse_status(data: bytes, sid: int, n: int) -> Optional[List[int]]:
    d = (C.c_uint8 * 16)()
    buf = (C.c_uint8 * len(data)).from_buffer_copy(data)
    return list(d[:n]) if lib().c_parse(buf, len(data), sid, n, d) else None


def ntc_c(ratio: float) -> float:
    return float(lib().c_ntc(ratio))


class Permit:
    """The firmware's rule for who may move the arm."""

    def __init__(self):
        self._p = lib().c_permit()

    key = property(lambda self: int(lib().c_permit_get(self._p, 0)))
    stops = property(lambda self: int(lib().c_permit_get(self._p, 1)))

    def ok(self, key: int) -> bool:
        return bool(lib().c_permit_ok(self._p, key))

    def stop(self) -> None:
        lib().c_permit_stop(self._p)

    def grant(self, rnd: int, stops: int) -> bool:
        return bool(lib().c_permit_grant(self._p, rnd, stops))

    def __del__(self):
        if getattr(self, "_p", None):
            _lib.c_permit_free(self._p)


class RecentIds:
    """The firmware's memory of the last movements' numbers."""

    def __init__(self):
        self._r = lib().c_ids()

    def seen(self, i: int) -> bool:
        return bool(lib().c_ids_seen(self._r, i))

    def add(self, i: int) -> None:
        lib().c_ids_add(self._r, i)

    def __del__(self):
        if getattr(self, "_r", None):
            _lib.c_ids_free(self._r)


class Guard:
    """The firmware's charger guard."""

    def __init__(self):
        self._g = lib().c_guard()

    def step(self, want: Optional[bool], temp_c: float, now_ms: int = 0, minutes: int = L.LEASE_MIN) -> Tuple[bool, str]:
        """want: a new request (True / False), or None = time passes."""
        on = lib().c_guard_step(self._g, -1 if want is None else int(want), temp_c, int(now_ms), int(minutes))
        return bool(on), lib().c_guard_why(self._g).decode()

    def pause(self, on: bool, temp_c: float, now_ms: int = 0) -> Tuple[bool, str]:
        on = lib().c_guard_pause(self._g, int(on), temp_c, int(now_ms))
        return bool(on), lib().c_guard_why(self._g).decode()

    def __del__(self):
        if getattr(self, "_g", None):
            _lib.c_guard_free(self._g)
