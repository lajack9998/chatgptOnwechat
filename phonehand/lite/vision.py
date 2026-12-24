"""Eyes of the low-cost edition: one camera looking straight down.

The printed A4 template carries six tags at known places, so every picture tells where the board is.  A point at
height z above the board is then found with the camera centre (fitted by robot.calibrate; nominal until then).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import params as L

_DET = None


def find_tags(img: np.ndarray) -> Dict[int, np.ndarray]:
    """Tag id -> 4 corners (px), in the printed order: top left, top right, bottom right, bottom left."""
    global _DET
    if _DET is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 5
        _DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cs, ids, _ = _DET.detectMarkers(g)
    out: Dict[int, np.ndarray] = {}
    if ids is not None:
        for c, i in zip(cs, np.asarray(ids).ravel()):
            i = int(i)
            # a picture of a tag on the phone's screen must not count: keep the known ids only, the largest one
            if (i in L.TAGS or i == L.HEAD_TAG) and (i not in out or cv2.contourArea(c[0]) > cv2.contourArea(out[i])):
                out[i] = c[0].astype(np.float64)
    return out


def tag_corners(x: float, y: float, size: float) -> np.ndarray:
    s = size / 2
    return np.array([[x - s, y + s], [x + s, y + s], [x + s, y - s], [x - s, y - s]])


@dataclass
class Eye:
    H: List[List[float]]                      # undistorted px -> mm on the board
    k1: float = 0.0                           # radial distortion, radius in half diagonals of the picture
    size: Tuple[int, int] = L.CAM_PX          # picture (w, h)
    cam: Tuple[float, float, float] = L.CAM   # lens centre
    residual_mm: float = 0.0

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, img: np.ndarray, k1: Optional[float] = None, cam=L.CAM) -> "Eye":
        """From one picture; needs at least four of the six board tags."""
        t = {i: c for i, c in find_tags(img).items() if i in L.TAGS}
        if len(t) < 4:
            raise RuntimeError(f"只看到 {len(t)} 个底板定位码（至少要 4 个）：检查相机对焦、光线和遮挡")
        px = np.concatenate([t[i] for i in t])
        mm = np.concatenate([tag_corners(*L.TAGS[i], L.TAG_MM) for i in t])
        size = (img.shape[1], img.shape[0])

        def homog(k):
            return cv2.findHomography(cls._und(px, k, size), mm, 0)[0]

        def res(k):
            return (cls._apply(homog(k[0]), cls._und(px, k[0], size)) - mm).ravel()
        k = float(least_squares(res, [0.0], bounds=(-0.4, 0.4)).x[0]) if k1 is None else k1
        r = res([k]).reshape(-1, 2)
        e = cls(homog(k).tolist(), k, size, tuple(cam), float(np.sqrt((r ** 2).sum(1).mean())))
        if e.residual_mm > 0.6:
            raise RuntimeError(f"定位码与模板对不上（误差 {e.residual_mm:.2f} mm）：模板是否按 100% 打印、贴平？")
        return e

    @staticmethod
    def _und(p, k, size):
        c = np.array([size[0] / 2, size[1] / 2])
        d = np.asarray(p, float).reshape(-1, 2) - c
        r2 = (d ** 2).sum(1, keepdims=True) / (c ** 2).sum()
        return c + d * (1 + k * r2)

    @staticmethod
    def _apply(H, p):
        q = np.c_[p, np.ones(len(p))] @ np.asarray(H, float).T
        return q[:, :2] / q[:, 2:]

    # ------------------------------------------------------------------ mapping
    def to_mm(self, px, z: float) -> np.ndarray:
        """Picture points (n, 2) -> mm at height z."""
        b = self._apply(self.H, self._und(px, self.k1, self.size))
        c = np.array(self.cam[:2])
        return c + (b - c) * (self.cam[2] - z) / self.cam[2]

    def to_px(self, mm, z: float) -> np.ndarray:
        c = np.array(self.cam[:2])
        b = c + (np.asarray(mm, float).reshape(-1, 2) - c) * self.cam[2] / (self.cam[2] - z)
        u = self._apply(np.linalg.inv(np.array(self.H)), b)
        ctr = np.array([self.size[0] / 2, self.size[1] / 2])
        d = u - ctr
        n = (ctr ** 2).sum()
        p = d.copy()
        for _ in range(12):                                          # invert the distortion
            p = d / (1 + self.k1 * (p ** 2).sum(1, keepdims=True) / n)
        return ctr + p

    def head(self, img: np.ndarray) -> Optional[np.ndarray]:
        """Where the pen is (mm), from the tag on top of the pen head."""
        t = find_tags(img).get(L.HEAD_TAG)
        return None if t is None else self.to_mm(t, L.HEAD_Z).mean(0)

    def warp(self, img: np.ndarray, corners_mm, z: float, w: int, h: int) -> np.ndarray:
        """The flat patch with these corners (TL, TR, BR, BL) at height z, straightened to w x h px."""
        c = np.asarray(corners_mm, float)
        gx, gy = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
        u, v = gx.ravel()[:, None], gy.ravel()[:, None]
        mm = (1 - v) * ((1 - u) * c[0] + u * c[1]) + v * ((1 - u) * c[3] + u * c[2])
        m = self.to_px(mm, z).astype(np.float32).reshape(h, w, 2) - 0.5
        return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR)

    def dict(self) -> dict:
        return asdict(self)


@dataclass
class PhoneProfile:
    """One phone model as it lies in the cradle.  Only the thickness is typed in; the camera measures the rest."""
    name: str
    thickness: float                                # with its case, at the deck
    screen: List[List[float]] = field(default_factory=list)      # lit area, mm: TL, TR, BR, BL
    nav: str = "gesture"                            # go home by swiping up, or "buttons": tap the middle of the bottom bar

    @property
    def z(self) -> float:
        return L.DECK_Z + self.thickness

    @property
    def size(self) -> Tuple[float, float]:
        s = np.asarray(self.screen)
        return float(np.linalg.norm(s[1] - s[0])), float(np.linalg.norm(s[3] - s[0]))

    def at(self, fx: float, fy: float) -> np.ndarray:
        """Fraction of the screen (from the top left) -> mm on the board."""
        s = np.asarray(self.screen)
        return (1 - fy) * ((1 - fx) * s[0] + fx * s[1]) + fy * ((1 - fx) * s[3] + fx * s[2])

    def problems(self) -> List[str]:
        out = []
        w, h = self.size
        if not (L.PHONE_T[0] - .5 <= self.thickness <= L.PHONE_T[1] + .5):
            out.append(f"手机厚度 {self.thickness:.1f} mm 超出支持范围 {L.PHONE_T[0]:.0f}–{L.PHONE_T[1]:.0f} mm")
        if not (50 <= w <= 88 and 95 <= h <= 178):
            out.append(f"屏幕 {w:.0f}×{h:.0f} mm 超出支持范围：放不下，或屏幕没找对")
        x, y = self.at(0.5, 0.5)
        if abs(x) > 4:
            out.append(f"手机中心偏了 {x:+.1f} mm：左右居中放，否则无线充电对不准")
        if not (L.COIL_Y[0] - 4 <= y <= L.COIL_Y[1] + 4):
            out.append("手机中部超出充电线圈的滑动范围")
        return out


def find_screen(img: np.ndarray, eye: Eye, z: float) -> List[List[float]]:
    """The lit screen (showing the plain white set-up page): its four corners in mm.  The screen is separated from
    the bright paper by the phone's dark frame, and it is what is bright around the point (0, 70) of the board."""
    k = 8.0
    x0, x1, y0, y1 = -50.0, 50.0, -6.0, 188.0
    p = eye.warp(img, [[x0, y1], [x1, y1], [x1, y0], [x0, y0]], z, int((x1 - x0) * k), int((y1 - y0) * k))
    g = cv2.GaussianBlur(p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (0, 0), 2.0)
    mid = np.s_[int((y1 - 105) * k):int((y1 - 40) * k), int((-22 - x0) * k):int((22 - x0) * k)]     # inside any phone
    lit = float(np.median(g[mid]))
    if lit < 90:
        raise RuntimeError("屏幕中部不亮：先在手机上打开白色的设置页，并把亮度调高")
    m = (g > lit * 0.6).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    i = int(np.argmax(np.bincount(lab[mid].ravel(), minlength=2)[1:])) + 1        # not a black square or dot of the page
    bx, by, bw, bh, area = st[i]
    if bx == 0 or by == 0 or bx + bw == m.shape[1] or by + bh == m.shape[0] or area < 0.85 * bw * bh:
        raise RuntimeError("分不清屏幕和周围：手机边框是浅色的话，在屏幕四周贴一圈黑色胶带，或手动输入四个角")
    m = (lab == i)
    # each side: the edge position along rows / columns of the middle 70 %, straight line, outliers dropped
    ys = np.arange(by + int(bh * .15), by + int(bh * .85), 3)
    xs = np.arange(bx + int(bw * .2), bx + int(bw * .8), 3)

    def sub(line, a, step):                                            # half-brightness crossing, sub-pixel
        b = a + step
        if not (0 <= b < len(line)):
            return float(a)
        va, vb = float(line[a]), float(line[b])
        return a + step * float(np.clip((va - lit * .5) / max(va - vb, 1e-6), 0, 3))
    left = [sub(g[y], int(np.argmax(m[y])), -1) for y in ys]
    right = [sub(g[y], m.shape[1] - 1 - int(np.argmax(m[y][::-1])), 1) for y in ys]
    xs = np.arange(bx + int(bw * .08), bx + int(bw * .92), 3)          # with a notch only the outer "ears" reach the top
    top = [sub(g[:, x], int(np.argmax(m[:, x])), -1) for x in xs]
    bot = [sub(g[:, x], m.shape[0] - 1 - int(np.argmax(m[:, x][::-1])), 1) for x in xs]

    def line(t, v):
        t, v = np.asarray(t, float), np.asarray(v, float)
        ok = np.ones(len(t), bool)
        for _ in range(4):
            c = np.polyfit(t[ok], v[ok], 1)
            r = np.abs(v - np.polyval(c, t))
            ok = r <= max(1.0, 2.5 * float(np.median(r)))
        return c

    def end(v):
        """Line through the outermost points: rounded corners, a notch or a camera hole only cut the screen short."""
        v = np.asarray(v, float)                                       # smaller = further out
        n = len(v) // 4                                                # the outer quarter on each side
        i = np.r_[np.arange(n), np.arange(len(v) - n, len(v))]
        ok = np.r_[v[:n] < np.percentile(v[:n], 5) + .5 * k, v[-n:] < np.percentile(v[-n:], 5) + .5 * k]
        c = line(xs[i][ok], v[i][ok])
        near = np.abs(v - np.polyval(c, xs)) < .3 * k
        return line(xs[near], v[near]) if near.sum() > 10 else c
    lf, rt, tp, bt = line(ys, left), line(ys, right), end(top), -end(-np.asarray(bot, float))

    def cross(v, h):                                                   # x = v0 y + v1,  y = h0 x + h1
        y = (h[0] * v[1] + h[1]) / (1 - h[0] * v[0])
        return [x0 + (v[0] * y + v[1] + 0.5) / k, y1 - (y + 0.5) / k]
    c = [cross(lf, tp), cross(rt, tp), cross(rt, bt), cross(lf, bt)]
    a = np.asarray(c)
    if abs(np.linalg.norm(a[1] - a[0]) - np.linalg.norm(a[2] - a[3])) > 1.5 or \
       abs(np.linalg.norm(a[3] - a[0]) - np.linalg.norm(a[2] - a[1])) > 1.5:
        raise RuntimeError("找到的屏幕不是长方形：检查反光，或手动输入四个角")
    return [[round(float(x), 3), round(float(y), 3)] for x, y in c]


def check_screen(img: np.ndarray, eye: Eye, prof: PhoneProfile) -> float:
    """The set-up page has two squares at 1/4 and 3/4 of the screen's width.  If they are not where the found screen
    has them, something else was found (a white phone's outline), and every tap would be stretched.  A third square
    below tells the real height / width.  Returns how much too tall the found screen is (mm)."""
    w, h = prof.size
    k = 8.0
    c = [prof.at(0, .25).tolist(), prof.at(1, .25).tolist(), prof.at(1, .75).tolist(), prof.at(0, .75).tolist()]
    p = eye.warp(img, c, prof.z, int(w * k), int(h * k / 2))
    g = cv2.GaussianBlur(p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (0, 0), 2.0)
    n, _, st, ctr = cv2.connectedComponentsWithStats((g < .5 * np.median(g)).astype(np.uint8))
    m = [ctr[i] / k for i in range(1, n) if 3.0 < st[i, 4] / k ** 2 < 25.0 and .7 < st[i, 2] / st[i, 3] < 1.4]
    pairs = [(a, b, c) for a in m for b in m for c in m
             if b[0] - a[0] > .3 * w and abs(b[1] - a[1]) < 3.0 and abs(c[1] - a[1] - .14 * w) < 3.0]
    if not pairs:
        raise RuntimeError("没看清设置页上的三个黑方块：手机上打开 http://phonehand.local/touch，不要缩放网页")
    a, b, c = min(pairs, key=lambda q: abs(q[0][0] - w / 4) + abs(q[1][0] - .75 * w))
    if abs(2 * (b[0] - a[0]) - w) > 2.0 or abs((a[0] + b[0]) / 2 - w / 2) > 1.5:
        raise RuntimeError(f"找到的不是屏幕（量得宽 {w:.0f} mm，按网页应为 {2 * (b[0] - a[0]):.0f} mm），多半是浅色边框："
                           "在屏幕四周贴一圈黑色胶带，或手动输入四个角")
    return h - w * (1.3 + (c[0] / w - .3) / .4 * 1.3)


def find_mark(before: np.ndarray, after: np.ndarray, eye: Eye, prof: PhoneProfile, at_mm) -> Optional[np.ndarray]:
    """Centre (mm) of the dot the phone drew where the pen touched, near the aimed point."""
    k, r = 10.0, 9.0
    x, y = at_mm
    box = [[x - r, y + r], [x + r, y + r], [x + r, y - r], [x - r, y - r]]
    n = int(2 * r * k)
    a, b = (eye.warp(i, box, prof.z, n, n) for i in (before, after))
    if a.ndim == 3:
        a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (a, b))
    d = cv2.GaussianBlur(a.astype(np.float32) - b.astype(np.float32), (0, 0), 2)
    if d.max() < 50:
        return None
    m = (d > d.max() * .5).astype(np.uint8)
    _, lab, st, ctr = cv2.connectedComponentsWithStats(m)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    mm2 = st[i, cv2.CC_STAT_AREA] / k ** 2
    if not 2.0 <= mm2 <= 30.0:
        return None
    return np.array([x - r + (ctr[i][0] + .5) / k, y + r - (ctr[i][1] + .5) / k])


def px_per_mm(eye: Eye, z: float) -> float:
    a, b = eye.to_px([[-10, 90], [10, 90]], z)
    return float(math.hypot(*(b - a)) / 20.0)
