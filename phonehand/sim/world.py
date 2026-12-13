"""Synthetic eye-camera images of the workcell: the phone (screen content warped in perspective,
ArUco tags on the bumper ears) and the operating index finger with its nail fiducial.

The images go through the *same* vision code as real camera frames, so the simulation exercises the
complete perception -> brain -> motion loop, including detection noise, blur and quantisation.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..model import params as P
from ..vision.camera import Camera
from ..vision import tracking as TR


@lru_cache(maxsize=None)
def _tag_img(tag_id: int, px: int = 120, border_frac: float = 0.1) -> np.ndarray:
    """Tag with a white quiet zone: the black square fills (1 - 2*border_frac) of the image."""
    inner = int(round(px * (1 - 2 * border_frac)))
    tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(TR.DICT), tag_id, inner)
    out = np.full((px, px), 255, np.uint8)
    o = (px - inner) // 2
    out[o:o + inner, o:o + inner] = tag
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def _warp_into(dst: np.ndarray, src: np.ndarray, quad_px: np.ndarray) -> None:
    """Paste src (BGR) into dst over the image quad (TL, TR, BR, BL)."""
    h, w = src.shape[:2]
    S = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(S, quad_px.astype(np.float32))
    H, W = dst.shape[:2]
    warped = cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    dst[mask > 0] = warped[mask > 0]


def render_view(cam: Camera, T_world_phone: np.ndarray, screen_rgb: np.ndarray,
                finger_frames: Optional[Sequence[np.ndarray]] = None, finger_seg_specs=None,
                noise: float = 2.0, blur: float = 0.6, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    H, W = cam.height, cam.width
    img = np.full((H, W, 3), (92, 98, 104), np.uint8)

    def proj(pts_phone):
        pw = np.asarray(pts_phone, float) @ T_world_phone[:3, :3].T + T_world_phone[:3, 3]
        uv, _ = cam.project(pw)
        return uv

    Wp, Hp, Tp = P.PHONE.body
    bw = P.BUMPER_WALL
    body = np.array([[-Wp / 2 - bw, Hp / 2 + bw, 0.6], [Wp / 2 + bw, Hp / 2 + bw, 0.6],
                     [Wp / 2 + bw, -Hp / 2 - bw, 0.6], [-Wp / 2 - bw, -Hp / 2 - bw, 0.6]])
    cv2.fillConvexPoly(img, proj(body).astype(np.int32), (40, 40, 44), lineType=cv2.LINE_AA)
    sw, sh = P.PHONE.screen
    scr = np.array([[-sw / 2, sh / 2, 0], [sw / 2, sh / 2, 0], [sw / 2, -sh / 2, 0], [-sw / 2, -sh / 2, 0]])
    _warp_into(img, cv2.cvtColor(screen_rgb, cv2.COLOR_RGB2BGR), proj(scr))
    for tid, c in TR.bumper_tag_centres().items():
        ear = TR.tag_corners(c, 12.0)                         # 12 mm ear; tag image has a 1 mm quiet zone
        _warp_into(img, _tag_img(tid, 120, 1.0 / 12.0), proj(ear))
    if finger_frames is not None:
        _draw_finger(img, cam, finger_frames, finger_seg_specs)
    rng = rng or np.random.default_rng()
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise > 0:
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def _draw_finger(img: np.ndarray, cam: Camera, F: Sequence[np.ndarray], segs) -> None:
    """Index finger as shaded tapered segments (proximal -> distal), then the nail tag on top."""
    K = cam.K
    f = K[0, 0]
    for k, seg in enumerate(segs):
        T = F[k + 1]
        a = T[:3, 3]
        b = (T @ np.array([seg.L, 0, 0, 1.0]))[:3]
        (ua, ub), (za, zb) = cam.project(np.array([a, b]))
        if min(za, zb) <= 1:
            continue
        ra, rb = f * seg.w0 / 2 / za, f * seg.w1 / 2 / zb
        d = ub - ua
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        poly = np.array([ua + n * ra, ub + n * rb, ub - n * rb, ua - n * ra], np.int32)
        cv2.fillConvexPoly(img, poly, (170, 182, 196), lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(np.int32(ua)), int(ra), (160, 172, 186), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(np.int32(ub)), int(rb), (175, 186, 200), -1, lineType=cv2.LINE_AA)
    # nail fiducial: 7 mm white sticker with a 6 mm tag, on the flat nail seat of the distal phalanx
    seg = segs[2]
    c_loc, _ = TR.nail_tag_pose(seg)
    s = P.FIDUCIAL_NAIL[0] / 2
    T = F[3]
    loc = np.array([[c_loc[0] - s, c_loc[1] + s, c_loc[2]], [c_loc[0] + s, c_loc[1] + s, c_loc[2]],
                    [c_loc[0] + s, c_loc[1] - s, c_loc[2]], [c_loc[0] - s, c_loc[1] - s, c_loc[2]]])
    pw = loc @ T[:3, :3].T + T[:3, 3]
    # only visible if the nail faces the camera
    nrm = T[:3, 2]
    to_cam = cam.T_world_cam[:3, 3] - pw.mean(0)
    if nrm @ to_cam > 0:
        uv, _ = cam.project(pw)
        _warp_into(img, _tag_img(TR.NAIL_IDS["right_index"], 140, 0.5 / 7.0), uv)
