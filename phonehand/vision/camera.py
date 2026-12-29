"""Pinhole camera model for the stereo 'eyes' and an OpenCV capture wrapper for the real UVC modules."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..model import params as P


@dataclass
class Camera:
    """Intrinsics K (no distortion after calibration/undistortion) + pose T_world_cam (z forward, x right, y down)."""
    width: int = P.EYES.sensor_px[0]
    height: int = P.EYES.sensor_px[1]
    hfov_deg: float = P.EYES.hfov_deg
    T_world_cam: np.ndarray = field(default_factory=lambda: np.eye(4))
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    # calibration error of the *believed* camera (sim): focal scale (fraction), principal point (px, x / y)
    k_err: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    K_cal: Optional[np.ndarray] = None       # intrinsics from vision/calibrate.py (real eyes), else the nominal ones

    @property
    def K(self) -> np.ndarray:
        if self.K_cal is not None:
            return np.asarray(self.K_cal, float)
        f = self.width / 2 / math.tan(math.radians(self.hfov_deg / 2)) * (1.0 + self.k_err[0])
        return np.array([[f, 0, self.width / 2 + self.k_err[1]], [0, f, self.height / 2 + self.k_err[2]], [0, 0, 1.0]])

    @property
    def T_cam_world(self) -> np.ndarray:
        return np.linalg.inv(self.T_world_cam)

    def project(self, pts_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """-> (N x 2 pixel coords, N depths)."""
        p = np.asarray(pts_world, float).reshape(-1, 3)
        Tc = self.T_cam_world
        pc = p @ Tc[:3, :3].T + Tc[:3, 3]
        uv = pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3], pc[:, 2]

    def scaled(self, s: float) -> "Camera":
        """Same optics at a lower resolution (for fast simulation)."""
        return Camera(int(round(self.width * s)), int(round(self.height * s)), self.hfov_deg, self.T_world_cam.copy(),
                      self.dist.copy(), (self.k_err[0], self.k_err[1] * s, self.k_err[2] * s))


def calibrated(true_cams: Tuple["Camera", "Camera"], rng: np.random.Generator,
               f_err: float = 0.003, pp_err_px: float = 1.5, rot_err_deg: float = 0.05,
               base_err_mm: float = 0.15, head_rot_deg: float = 0.3, head_mm: float = 1.0) -> Tuple["Camera", "Camera"]:
    """What the robot believes after a good ChArUco calibration (vision/calibrate.py): each eye's focal
    length off by ~f_err, principal point by ~pp_err_px (full-resolution px), and the right eye's pose
    relative to the left off by ~rot_err_deg and ~base_err_mm.  Values are 1-sigma, typical of a board
    calibration with ~0.3 px RMS reprojection error.  On top, the head's pose relative to the arms
    (hand-eye calibration, plus the head servos' backlash) is off by ~head_rot_deg and ~head_mm: it moves
    both believed eyes together, so what the eyes measure relative to each other (fingertip vs. phone) is
    hardly affected, but every open-loop move planned from a sighting is."""
    from scipy.spatial.transform import Rotation
    H = np.eye(4)
    H[:3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0, head_rot_deg, 3))).as_matrix()
    H[:3, 3] = rng.normal(0, head_mm, 3)
    Tl0 = true_cams[0].T_world_cam
    head = Tl0 @ H @ np.linalg.inv(Tl0)                  # error about the left eye
    out = []
    for i, c in enumerate(true_cams):
        s = c.width / P.EYES.sensor_px[0]
        ke = (float(rng.normal(0, f_err)), float(rng.normal(0, pp_err_px)) * s, float(rng.normal(0, pp_err_px)) * s)
        T = c.T_world_cam.copy()
        if i == 1:
            Tl = true_cams[0].T_world_cam
            d = np.eye(4)
            d[:3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0, rot_err_deg, 3))).as_matrix()
            d[:3, 3] = rng.normal(0, base_err_mm, 3)
            T = Tl @ d @ np.linalg.inv(Tl) @ T          # error expressed in the left eye's frame
        out.append(Camera(c.width, c.height, c.hfov_deg, head @ T, c.dist.copy(), ke))
    return out[0], out[1]


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """T_world_cam for a camera at `eye` looking at `target` (image y axis ~ -up)."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, -up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, np.array([1.0, 0, 0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def stereo_rig(scene, s: float = 1.0) -> Tuple[Camera, Camera]:
    """The two eyes of the head, 63 mm apart along the phone's u axis, verging on the screen centre."""
    Ph = scene.phone_world()
    eye_c = scene.eye_world()
    target = scene.screen_point(0.0, 0.0)
    up = Ph[:3, 1]                       # phone +v (top of the screen) is 'up' in the image
    xdir = Ph[:3, 0]
    cams = []
    for sgn in (-1, 1):
        e = eye_c + sgn * xdir * P.EYES.ipd / 2
        cams.append(Camera(T_world_cam=look_at(e, target, up)).scaled(s))
    return cams[0], cams[1]


def stereo_from_calibration(path: str, T_world_left: np.ndarray) -> Tuple[Camera, Camera]:
    """The two eyes as calibrated by vision/calibrate.py (eyes_calib.json): measured intrinsics and the right
    eye's measured pose relative to the left; T_world_left is the left eye's pose in the workcell (hand-eye
    calibration).  Frames from CvCamera(..., calib=cam) are undistorted, so the models use no distortion."""
    import json
    with open(path) as f:
        c = json.load(f)
    w, h = c["image_size"]
    R = np.asarray(c["R_left_right"], float)
    t = np.asarray(c["t_left_right_m"], float) * 1000.0
    X = np.eye(4)                       # OpenCV: x_right = R x_left + t
    X[:3, :3], X[:3, 3] = R, t
    T_world_right = np.asarray(T_world_left, float) @ np.linalg.inv(X)
    left = Camera(w, h, T_world_cam=np.asarray(T_world_left, float), K_cal=np.asarray(c["left"]["K"], float))
    right = Camera(w, h, T_world_cam=T_world_right, K_cal=np.asarray(c["right"]["K"], float))
    left.dist_cal, right.dist_cal = np.asarray(c["left"]["dist"], float), np.asarray(c["right"]["dist"], float)
    return left, right


class CvCamera:
    """Real camera (UVC) via OpenCV; returns BGR frames.  Calibrate with vision/calibrate.py; given the
    calibrated Camera (stereo_from_calibration), frames are undistorted so that the pinhole model holds."""

    def __init__(self, index: int, width: int = 3840, height: int = 2160, fps: int = 30,
                 calib: Optional[Camera] = None):
        import cv2
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.maps = None
        if calib is not None and getattr(calib, "dist_cal", None) is not None:
            K = calib.K
            self.maps = cv2.initUndistortRectifyMap(K, calib.dist_cal, None, K, (calib.width, calib.height), cv2.CV_16SC2)

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self.cap.read()
        if not ok:
            return None
        if self.maps is not None:
            import cv2
            frame = cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
        return frame

    def close(self):
        self.cap.release()
