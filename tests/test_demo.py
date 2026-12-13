import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.tracking.demo import compose, draw_bev, draw_camera, ego_xy, project_global, track_color  # noqa: E402
from src.tracking.lift import quat_to_matrix  # noqa: E402

# Camera looking straight ahead: camera z -> ego x, camera x -> ego -y, camera y -> ego -z.
FORWARD_CAM = {"rotation": [0.5, -0.5, 0.5, -0.5], "translation": [1.5, 0.0, 1.5]}
K = [[1250.0, 0, 800.0], [0, 1250.0, 450.0], [0, 0, 1]]
IDENTITY_POSE = {"rotation": [1, 0, 0, 0], "translation": [0, 0, 0]}


def test_forward_camera_calibration_is_what_we_think():
    np.testing.assert_allclose(quat_to_matrix(FORWARD_CAM["rotation"]) @ [0, 0, 1], [1, 0, 0], atol=1e-12)


def test_point_straight_ahead_projects_to_image_centre():
    uv, depth = project_global([[21.5], [0.0], [1.5]], IDENTITY_POSE, FORWARD_CAM, K)
    assert depth[0] == pytest.approx(20.0)
    np.testing.assert_allclose(uv[:, 0], [800, 450], atol=1e-6)
    uv_left, _ = project_global([[21.5], [2.0], [1.5]], IDENTITY_POSE, FORWARD_CAM, K)
    assert uv_left[0, 0] < 800                       # objects to the left appear left in the image


def test_ego_xy_undoes_pose():
    pose = {"rotation": [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)], "translation": [100, 50, 0]}
    assert ego_xy((100, 60), 0.0, pose) == pytest.approx((10.0, 0.0))


def test_colours_are_stable_and_distinct():
    assert track_color(3) == track_color(3)
    assert len({track_color(i) for i in range(20)}) == 20


def test_rendering_produces_annotated_frames():
    img = np.full((900, 1600, 3), 90, np.uint8)
    cam = draw_camera(img, [{"track_id": 1, "group": "vehicle", "box": [600, 400, 900, 600], "confirmed": True}],
                      [{"track_id": 2, "group": "person", "uv": (1200, 500), "depth": 15.0},
                       {"track_id": 3, "group": "vehicle", "uv": (5000, 500), "depth": 15.0}])   # off-screen: skipped
    assert cam.shape == img.shape and not np.array_equal(cam, img)
    assert (cam[:, 1100:1300] != 90).any()            # missed marker drawn
    bev = draw_bev(600, {1: [(5, 0), (10, 0)]}, {1: (10, 0)}, [(2, 15, 3)])
    frame = compose(cam, bev, "header", "footer", height=270)
    assert frame.shape == (270 + 68, 480 + 270, 3)
