"""Phone / fingertip tracking from the eye cameras.

* Phone: four ArUco DICT_4X4_50 tags (ids 0-3, 10 mm) on the TPU bumper ears give the phone pose
  (solvePnP) -> exact homography of the screen plane -> rectified 'screenshot' at native resolution.
* Fingertip: a 7 mm ArUco tag on the nail of the operating index (id 10) and of the holding thumb (id 11);
  with the tag's known place on the distal phalanx the pad contact point follows; with two eyes its corners
  are triangulated (depth to ~0.1 mm at 300 mm), which gives the pad height above the glass.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..model import params as P
from ..model.kinematics import pad_contact, pad_offset
from .camera import Camera

DICT = cv2.aruco.DICT_4X4_50
BUMPER_TAG = 10.0                    # mm (printed on 12 mm ears)
NAIL_TAG = P.FIDUCIAL_NAIL[0] - 1.0  # 6 mm black square on a 7 mm white sticker
NAIL_IDS = {"right_index": 10, "left_thumb": 11}


def bumper_tag_centres() -> Dict[int, np.ndarray]:
    """Tag centres in the phone frame (origin = screen centre, +u right, +v up, +n out of the glass)."""
    Wp, Hp, _ = P.PHONE.body
    cx, cy, z = Wp / 2 - 8.0, Hp / 2 + 6.6, 0.6
    return {0: np.array([-cx, cy, z]), 1: np.array([cx, cy, z]), 2: np.array([-cx, -cy, z]), 3: np.array([cx, -cy, z])}


def tag_corners(centre: np.ndarray, size: float, R: np.ndarray = np.eye(3)) -> np.ndarray:
    """ArUco corner order (TL, TR, BR, BL) for a tag whose x/y axes are R[:,0], R[:,1] (y up in the tag)."""
    h = size / 2
    loc = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    return centre + loc @ R.T


def nail_tag_pose(digit_spec_segment) -> Tuple[np.ndarray, np.ndarray]:
    """(tag centre, pulp's straight-palmar lowest point) in the distal phalanx frame (x along the phalanx, z
    dorsal); the contact on a tilted surface is kinematics.pad_contact (fingertip)."""
    from ..cad_geometry import nail_seat_centre
    seg = digit_spec_segment
    c = np.array(nail_seat_centre(seg))
    px, pz = pad_offset(seg.h1, seg.L)
    return c, np.array([px, 0.0, pz])


def _detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)


def detect(img: np.ndarray) -> Dict[int, np.ndarray]:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _detector().detectMarkers(gray)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            out[int(i)] = c.reshape(4, 2).astype(np.float64)
    return out


@dataclass
class PhonePose:
    T_cam_phone: np.ndarray        # 4x4
    reproj_px: float
    n_tags: int


def phone_pose(dets: Dict[int, np.ndarray], cam: Camera) -> Optional[PhonePose]:
    obj, img = [], []
    for i, c in bumper_tag_centres().items():
        if i in dets:
            obj.append(tag_corners(c, BUMPER_TAG))
            img.append(dets[i])
    if len(obj) < 2:
        return None
    obj = np.concatenate(obj).astype(np.float64)
    img = np.concatenate(img).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, cam.K, cam.dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return PhonePose(T, err, len(obj) // 4)


def screen_homography(pose: PhonePose, cam: Camera, px_per_mm: float) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Homography image -> rectified screen image (origin top-left of the active area, native orientation)."""
    sw, sh = P.PHONE.screen
    corners_mm = np.array([[-sw / 2, sh / 2, 0], [sw / 2, sh / 2, 0], [sw / 2, -sh / 2, 0], [-sw / 2, -sh / 2, 0]])
    T = pose.T_cam_phone
    pc = corners_mm @ T[:3, :3].T + T[:3, 3]
    uv = pc @ cam.K.T
    uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
    W, H = int(round(sw * px_per_mm)), int(round(sh * px_per_mm))
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    return cv2.getPerspectiveTransform(uv, dst), (W, H)


def rectify(img: np.ndarray, pose: PhonePose, cam: Camera, px_per_mm: float = 10.0) -> np.ndarray:
    Hm, size = screen_homography(pose, cam, px_per_mm)
    return cv2.warpPerspective(img, Hm, size, flags=cv2.INTER_AREA)


def screen_px_to_mm(x: float, y: float, px_per_mm: float) -> Tuple[float, float]:
    """Rectified-screen pixel -> phone (u, v) mm."""
    sw, sh = P.PHONE.screen
    return x / px_per_mm - sw / 2, sh / 2 - y / px_per_mm


def mm_to_native_px(u: float, v: float) -> Tuple[float, float]:
    sw, sh = P.PHONE.screen
    nx, ny = P.PHONE.px
    return (u + sw / 2) / sw * nx, (sh / 2 - v) / sh * ny


def native_px_to_mm(x: float, y: float) -> Tuple[float, float]:
    sw, sh = P.PHONE.screen
    nx, ny = P.PHONE.px
    return x / nx * sw - sw / 2, sh / 2 - y / ny * sh


def triangulate(c1: Camera, c2: Camera, uv1: np.ndarray, uv2: np.ndarray) -> np.ndarray:
    """Linear triangulation of matched pixels -> world points (N x 3).  Pinhole model: the pixels must be free
    of lens distortion - real frames are undistorted when they are grabbed (camera.CvCamera(..., calib=)),
    so the detections passed here already are."""
    P1 = c1.K @ c1.T_cam_world[:3, :]
    P2 = c2.K @ c2.T_cam_world[:3, :]
    X = cv2.triangulatePoints(P1, P2, uv1.T.astype(np.float64), uv2.T.astype(np.float64))
    return (X[:3] / X[3]).T


@dataclass
class TipEstimate:
    pad_phone: np.ndarray          # pad contact point in the phone frame (u, v, height above glass), mm
    nail_normal_phone: np.ndarray
    n_views: int


def _kabsch(obj: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Rigid transform T with X ~ R obj + t (least squares)."""
    A, B = obj - obj.mean(0), X - X.mean(0)
    U, _, Vt = np.linalg.svd(A.T @ B)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, X.mean(0) - R @ obj.mean(0)
    return T


def phone_pose_stereo(dets_l: Dict[int, np.ndarray], dets_r: Dict[int, np.ndarray], cl: Camera,
                      cr: Camera, prior: Optional[np.ndarray] = None) -> Optional[Tuple[np.ndarray, int]]:
    """Phone pose in the world from the bumper tag corners both eyes see, triangulated.  -> (T_world_phone,
    n_tags) or None.  Measured with the same two eyes as the fingertip, a calibration error moves the glass
    and the finger together, so the pad height above the glass stays right (a single-eye pose would not).

    Two tags fix the phone only up to a turn about the line through them: each tag's corners span 10 mm, so
    0.1 mm of corner noise is ~0.6 deg of that turn (2-3 deg were seen in the simulation, 3-6 mm at the far end
    of the screen).  With `prior` (a recent pose from >= 3 tags, world), that one turn is carried over from it
    and the rest - the other two turns and the position - comes from these two tags."""
    obj, X, cs = [], [], []
    for i, c in bumper_tag_centres().items():
        if i in dets_l and i in dets_r:
            obj.append(tag_corners(c, BUMPER_TAG))
            X.append(triangulate(cl, cr, dets_l[i], dets_r[i]))
            cs.append(np.asarray(c, float))
    if len(obj) < 2:
        return None
    O, Xc = np.concatenate(obj), np.concatenate(X)
    T = _kabsch(O, Xc)
    if len(obj) == 2 and prior is not None:
        from scipy.spatial.transform import Rotation
        a = cs[1] - cs[0]
        a = a / np.linalg.norm(a)                       # the line through the two tags, phone frame
        Rp = np.asarray(prior, float)[:3, :3]
        w = Rotation.from_matrix(Rp.T @ T[:3, :3]).as_rotvec()
        w = w - (w @ a) * a                             # the turn about that line: the prior's
        R = Rp @ Rotation.from_rotvec(w).as_matrix()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, Xc.mean(0) - R @ O.mean(0)
    return T, len(obj)


def fingertip(dets_l: Dict[int, np.ndarray], dets_r: Optional[Dict[int, np.ndarray]], cl: Camera, cr: Optional[Camera],
              T_world_phone: np.ndarray, tag_id: int, seg, digit: str = "index") -> Optional[TipEstimate]:
    """Pad contact point of the digit carrying nail tag `tag_id`, in the phone frame: the pad's lowest point
    toward the glass for the phalanx orientation the eyes measure (kinematics.pad_contact)."""
    if tag_id not in dets_l:
        return None
    c_loc, pad_loc = nail_tag_pose(seg)
    half = NAIL_TAG / 2
    # tag corners in the distal frame: tag x = phalanx x (toward the tip), tag y = phalanx y
    obj = np.array([[c_loc[0] - half, c_loc[1] + half, c_loc[2]], [c_loc[0] + half, c_loc[1] + half, c_loc[2]],
                    [c_loc[0] + half, c_loc[1] - half, c_loc[2]], [c_loc[0] - half, c_loc[1] - half, c_loc[2]]])
    if dets_r is not None and cr is not None and tag_id in dets_r:
        Xw = triangulate(cl, cr, dets_l[tag_id], dets_r[tag_id])
        # rigid fit (Kabsch) distal frame -> world
        A, B = obj - obj.mean(0), Xw - Xw.mean(0)
        U, _, Vt = np.linalg.svd(A.T @ B)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        t = Xw.mean(0) - R @ obj.mean(0)
        n = 2
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, dets_l[tag_id], cl.K, cl.dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        Rc = cv2.Rodrigues(rvec)[0]
        Tw = cl.T_world_cam
        R = Tw[:3, :3] @ Rc
        t = Tw[:3, :3] @ tvec.ravel() + Tw[:3, 3]
        n = 1
    pad_loc = pad_contact(digit, R.T @ -np.asarray(T_world_phone, float)[:3, 2])
    pad_w = R @ pad_loc + t
    Tpw = np.linalg.inv(T_world_phone)
    pad_p = Tpw[:3, :3] @ pad_w + Tpw[:3, 3]
    nn = Tpw[:3, :3] @ (R @ np.array([0, 0, 1.0]))
    return TipEstimate(pad_p, nn, n)
