import numpy as np

from phonehand.model import scene as SC
from phonehand.vision import tracking as TR
from phonehand.vision.camera import stereo_rig
from phonehand.sim.phone_ui import Phone
from phonehand.sim.world import render_view


def test_native_px_mm_round_trip():
    for x, y in ((0, 0), (500, 1200), (1100, 2500)):
        u, v = TR.native_px_to_mm(x, y)
        x2, y2 = TR.mm_to_native_px(u, v)
        assert abs(x2 - x) < 1e-6 and abs(y2 - y) < 1e-6


def test_phone_pose_from_synthetic_stereo():
    sc = SC.build_scene()
    cl, cr = stereo_rig(sc, 0.5)
    img = render_view(cl, sc.phone_world(), Phone().render(0.5), noise=2.0, rng=np.random.default_rng(0))
    pose = TR.phone_pose(TR.detect(img), cl)
    assert pose is not None and pose.n_tags >= 3
    T = cl.T_world_cam @ pose.T_cam_phone
    err = np.linalg.norm(T[:3, 3] - sc.phone_world()[:3, 3])
    assert err < 1.0            # mm


def test_two_tag_pose_takes_the_turn_about_the_tag_line_from_the_prior():
    """With two tags left in view the turn about the line through them is poorly fixed by 10 mm tags; a recent
    >= 3-tag prior carries that one turn over, the rest still comes from the two tags."""
    from scipy.spatial.transform import Rotation
    sc = SC.build_scene()
    cl, cr = stereo_rig(sc, 0.5)
    T = sc.phone_world()
    rng = np.random.default_rng(1)
    centres = TR.bumper_tag_centres()
    a = (centres[1] - centres[0]) / np.linalg.norm(centres[1] - centres[0])

    def dets(cam, ids):
        out = {}
        for i in ids:
            pw = TR.tag_corners(centres[i], TR.BUMPER_TAG) @ T[:3, :3].T + T[:3, 3]
            out[i] = cam.project(pw)[0] + rng.normal(0.0, 0.25, (4, 2))
        return out

    prior = T.copy()
    prior[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(np.radians(0.3) * np.array([0.6, 0.0, 0.8])).as_matrix()
    errs = {}
    for use_prior in (False, True):
        e = []
        for _ in range(20):
            Tm, n = TR.phone_pose_stereo(dets(cl, (0, 1)), dets(cr, (0, 1)), cl, cr,
                                         prior if use_prior else None)
            assert n == 2
            w = Rotation.from_matrix(T[:3, :3].T @ Tm[:3, :3]).as_rotvec()
            e.append(abs(np.degrees(w @ a)))
        errs[use_prior] = max(e)
    assert errs[True] < 0.5 and errs[True] < errs[False]
