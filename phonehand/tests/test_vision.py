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
