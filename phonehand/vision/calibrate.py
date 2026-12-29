"""Stereo calibration of the two eye cameras with a printed ChArUco board.

    python -m phonehand.vision.calibrate --left 0 --right 2 --out eyes_calib.json      # capture + solve
    python -m phonehand.vision.calibrate --images DIR --out eyes_calib.json            # solve from saved pairs

Print the board from ``board_image()`` (A4, 9 x 6 squares of 25 mm; measure a square after printing and
pass --square if it differs), tape it to something flat, and show it to both eyes from 15-25 different
positions and tilts (up to ~45 deg) at the working distance (~0.3 m), covering the whole image.  The
solver reports the RMS reprojection error per camera and for the stereo pair: below 0.5 px is good.

What it gives: K and distortion for each eye and the right eye's pose in the left eye's frame.  The eyes'
pose in the workcell (T_world_cam) is not calibrated here: the motion code only needs the phone and the
fingertip in the *eye* frame, both measured from tags by the same stereo pair.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SQUARES = (9, 6)
SQUARE_M = 0.025
MARKER_M = 0.018
DICT = "DICT_5X5_100"


def board(square: float = SQUARE_M, marker: float = MARKER_M):
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    return cv2.aruco.CharucoBoard(SQUARES, square, marker, d)


def board_image(px_per_m: float = 4000.0, square: float = SQUARE_M, marker: float = MARKER_M) -> np.ndarray:
    """Board image for printing (or for the synthetic test): 4000 px/m ~ 100 dpi."""
    b = board(square, marker)
    size = (int(SQUARES[0] * square * px_per_m), int(SQUARES[1] * square * px_per_m))
    return b.generateImage(size, marginSize=0, borderBits=1)


def detect(img: np.ndarray, b) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """-> (object points N x 3, image points N x 2) of the ChArUco corners seen, or (None, None)."""
    import cv2
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cc, ci, _, _ = cv2.aruco.CharucoDetector(b).detectBoard(gray)
    if ci is None or len(ci) < 8:
        return None, None
    obj, imgp = b.matchImagePoints(cc, ci)
    return obj.reshape(-1, 3).astype(np.float32), imgp.reshape(-1, 2).astype(np.float32)


def calibrate_mono(views: Sequence[Tuple[np.ndarray, np.ndarray]], size: Tuple[int, int]) -> Dict:
    import cv2
    obj = [v[0] for v in views]
    img = [v[1] for v in views]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    return {"rms_px": float(rms), "K": K, "dist": dist.ravel()}


def calibrate_stereo(pairs: Sequence[Tuple[np.ndarray, np.ndarray]], size: Tuple[int, int],
                     square: float = SQUARE_M, marker: float = MARKER_M) -> Dict:
    """pairs: (left image, right image).  Uses only the corners both eyes see in a pair."""
    import cv2
    b = board(square, marker)
    left, right, both = [], [], []
    for il, ir in pairs:
        ol, pl = detect(il, b)
        orr, pr = detect(ir, b)
        if ol is not None:
            left.append((ol, pl))
        if orr is not None:
            right.append((orr, pr))
        if ol is not None and orr is not None:
            kl = {tuple(np.round(o, 6)): p for o, p in zip(ol, pl)}
            kr = {tuple(np.round(o, 6)): p for o, p in zip(orr, pr)}
            common = [k for k in kl if k in kr]
            if len(common) >= 8:
                both.append((np.array(common, np.float32), np.array([kl[k] for k in common], np.float32),
                             np.array([kr[k] for k in common], np.float32)))
    if len(left) < 3 or len(right) < 3 or len(both) < 3:
        raise RuntimeError(f"too few board views (left {len(left)}, right {len(right)}, both {len(both)}); need >= 3, "
                           "15-25 recommended")
    L, R = calibrate_mono(left, size), calibrate_mono(right, size)
    rms, _, _, _, _, Rm, T, _, _ = cv2.stereoCalibrate(
        [x[0] for x in both], [x[1] for x in both], [x[2] for x in both],
        L["K"], L["dist"], R["K"], R["dist"], size, flags=cv2.CALIB_FIX_INTRINSIC)
    return {"image_size": list(size), "views": {"left": len(left), "right": len(right), "both": len(both)},
            "left": {"K": L["K"].tolist(), "dist": L["dist"].tolist(), "rms_px": L["rms_px"]},
            "right": {"K": R["K"].tolist(), "dist": R["dist"].tolist(), "rms_px": R["rms_px"]},
            "R_left_right": Rm.tolist(), "t_left_right_m": T.ravel().tolist(),
            "baseline_mm": float(np.linalg.norm(T) * 1000.0), "stereo_rms_px": float(rms)}


def _capture(left: int, right: int, n: int, outdir: Optional[str]) -> List[Tuple[np.ndarray, np.ndarray]]:
    import cv2
    from .camera import CvCamera
    cl, cr = CvCamera(left), CvCamera(right)
    pairs = []
    # a headless OpenCV build (opencv-contrib-python-headless) has no preview window: then a pair is taken on
    # ENTER in the terminal instead of SPACE in the window ("q" + ENTER = done)
    try:
        cv2.namedWindow("left | right")
        gui = True
    except cv2.error:
        gui = False
    print(f"show the board to both eyes; {'SPACE' if gui else 'ENTER'} = take a pair ({n} wanted), "
          f"{'ESC' if gui else 'q + ENTER'} = done")
    while len(pairs) < n:
        il, ir = cl.read(), cr.read()
        if il is None or ir is None:
            continue
        if gui:
            cv2.imshow("left | right", cv2.resize(np.hstack([il, ir]), None, fx=0.25, fy=0.25))
            k = cv2.waitKey(1) & 0xFF
        else:
            k = 27 if input().strip().lower() == "q" else 32
            il, ir = cl.read(), cr.read()               # the frames at the key press, not before it
            if il is None or ir is None:
                continue
        if k == 27:
            break
        if k == 32:
            pairs.append((il, ir))
            if outdir:
                os.makedirs(outdir, exist_ok=True)
                cv2.imwrite(os.path.join(outdir, f"pair{len(pairs):02d}_L.png"), il)
                cv2.imwrite(os.path.join(outdir, f"pair{len(pairs):02d}_R.png"), ir)
            print(f"  pair {len(pairs)}")
    if gui:
        cv2.destroyAllWindows()
    return pairs


def _load(d: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    import cv2
    out = []
    for fl in sorted(glob.glob(os.path.join(d, "*_L.png"))):
        fr = fl[:-6] + "_R.png"
        if os.path.exists(fr):
            out.append((cv2.imread(fl), cv2.imread(fr)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--left", type=int, default=0)
    ap.add_argument("--right", type=int, default=1)
    ap.add_argument("--images", help="folder of saved pairs (*_L.png / *_R.png) instead of live capture")
    ap.add_argument("--save", help="also save the captured pairs here")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--square", type=float, default=SQUARE_M, help="measured square size after printing (m)")
    ap.add_argument("--out", default="eyes_calib.json")
    ap.add_argument("--board", help="only write the ChArUco board image to print (PNG) and exit")
    a = ap.parse_args(argv)
    if a.board:
        import cv2
        cv2.imwrite(a.board, board_image())
        print("board ->", a.board, "(print at 100 %, then measure a square and pass --square)")
        return 0
    pairs = _load(a.images) if a.images else _capture(a.left, a.right, a.n, a.save)
    if not pairs:
        print("no image pairs")
        return 1
    h, w = pairs[0][0].shape[:2]
    res = calibrate_stereo(pairs, (w, h), a.square, a.square * MARKER_M / SQUARE_M)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("views", "baseline_mm", "stereo_rms_px")}),
          "left rms", round(res["left"]["rms_px"], 3), "right rms", round(res["right"]["rms_px"], 3), "->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
