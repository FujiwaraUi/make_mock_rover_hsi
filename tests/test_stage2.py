"""位置合わせのテスト。画素は手計算で求め、scan.py や sensors.py の式は期待値に使わない。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mock_rover.registration import (NO_DATA, OCCLUDED, OUTSIDE, SEEN, find_occluded,  # noqa: E402
                                     find_pixels, register)

OPTIONS = dict(neighbor_radius_spacings=2.0, max_neighbors=24, min_gap_m=0.1, min_inverse_gap=0.003)


def simple_geometry(line_origins=None):
    """東を向いたカメラ。行 = 仰角 +10〜-10°(1° ごと)、ライン = 右回りに -20〜+20°(1° ごと)。"""
    el = np.deg2rad(np.arange(10, -11, -1))[:, None]
    be = np.deg2rad(np.arange(-20, 21))[None, :]
    d = np.stack([np.cos(el) * np.cos(be), -np.cos(el) * np.sin(be), np.sin(el) * np.ones_like(be)], -1)
    east = np.eye(3)  # 前 = 東、左 = 北、上 = 上
    return {"R_world_hsi": east, "t_world_hsi": np.array([100.0, 50.0, 5.0]),
            "line_origins_hsi": np.zeros((41, 3)) if line_origins is None else line_origins,
            "ray_directions_hsi": d,
            # LiDAR は北向き(前 = 北、左 = 西)で、カメラの 1 m 北に置く
            "R_world_lidar": np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            "t_world_lidar": np.array([100.0, 51.0, 5.0])}


def test_hand_computed_pixels():
    g = simple_geometry()
    t = np.tan(np.deg2rad(10))
    points = np.array([
        [110, 50, 5],                         # 正面 → 行 10、ライン 20
        [110, 50 - 10 * t, 5],                # 南へ 10° = 右へ 10 ライン
        [110, 50 + 10 * t, 5],                # 北へ 10° = 左へ 10 ライン
        [110, 50, 5 + 10 * np.tan(np.deg2rad(5))],   # 上へ 5° = 5 行上
        [110, 50, 5 - 10 * np.tan(np.deg2rad(5))],   # 下へ 5°
        [90, 50, 5],                          # 真後ろ
        [110, 50, 5 + 10 * np.tan(np.deg2rad(10.4))],  # 上端の画素の中(半画素以内)
        [110, 50, 5 + 10 * np.tan(np.deg2rad(10.6))],  # 上端の画素の外
    ])
    pixels, inside, _ = find_pixels(points, g)
    np.testing.assert_array_equal(
        pixels[[0, 1, 2, 3, 4, 6]], [[10, 20], [10, 30], [10, 10], [5, 20], [15, 20], [0, 20]])
    np.testing.assert_array_equal(inside, [1, 1, 1, 1, 1, 0, 1, 0])


def test_lidar_to_world_and_no_data():
    g = simple_geometry()
    # LiDAR から見て 右(東)へ 10 m、後ろ(南)へ 1 m → 世界 (110, 50, 5) = カメラの正面
    xyz = np.array([[-1.0, -10.0, 0.0], [-1.0, 10.0, 0.0]])
    valid = np.ones((21, 41), bool)
    r = register({"valid_mask": valid}, g, {"xyz": xyz}, OPTIONS)
    np.testing.assert_allclose(r["points"], [[110, 50, 5], [90, 50, 5]])
    np.testing.assert_array_equal(r["point_pixels"], [[10, 20], [-1, -1]])
    np.testing.assert_array_equal(r["point_status"], [SEEN, OUTSIDE])
    valid[10, 20] = False
    r = register({"valid_mask": valid}, g, {"xyz": xyz}, OPTIONS)
    np.testing.assert_array_equal(r["point_pixels"][0], [-1, -1])
    assert r["point_status"][0] == NO_DATA


def test_line_origins_are_used():
    """ラインごとに始点が違う場合。ライン 30 の始点を 0.5 m 前に出し、その視線の上に点を置く。"""
    origins = np.zeros((41, 3))
    origins[:, 0] = np.linspace(0, 0.5, 41)
    g = simple_geometry(origins)
    local = origins[30] + 4.0 * g["ray_directions_hsi"][12, 30]
    pixels, inside, rays = find_pixels((local + g["t_world_hsi"])[None], g)
    np.testing.assert_array_equal(pixels, [[12, 30]])
    np.testing.assert_allclose(np.linalg.norm(rays), 4.0)


def _grid(step=0.002, half=0.1):
    a = np.arange(-half, half + step / 2, step)
    return [v.ravel() for v in np.meshgrid(a, a)]


def test_wall_behind_panel_is_hidden():
    """5 m 先の板(±0.05 rad)の後ろに 10 m 先の壁。板の範囲の壁だけが隠れる。"""
    y, z = _grid()
    wall = 10 * np.stack([np.ones_like(y), y + 0.0007, z + 0.0004], 1)
    front = (np.abs(y) <= 0.05) & (np.abs(z) <= 0.05)
    panel = 5 * np.stack([np.ones_like(y), y, z], 1)[front]
    hidden = find_occluded(np.concatenate([wall, panel]), 0.002, OPTIONS)
    y, z = wall[:, 1] / 10, wall[:, 2] / 10
    truth = (np.abs(y) <= 0.05) & (np.abs(z) <= 0.05)
    margin = np.maximum(np.abs(y), np.abs(z))
    clear = np.abs(margin - 0.05) > 0.002  # 輪郭から点の間隔 1 つ分は問わない
    np.testing.assert_array_equal(hidden[:len(wall)][clear], truth[clear])
    assert not hidden[len(wall):].any()


def test_grazing_flat_ground_is_not_hidden():
    """高さ 1.5 m から見た平らな地面は、60 m 先まで一つも隠れない。"""
    bearing, down = np.meshgrid(np.arange(-0.1, 0.1, 0.00215), np.arange(0.025, 0.4, 0.00215))
    b, e = bearing.ravel(), down.ravel()
    r = 1.5 / np.tan(e)
    rays = np.stack([r * np.cos(b), r * np.sin(b), np.full_like(r, -1.5)], 1)
    assert not find_occluded(rays, 0.00215, OPTIONS).any()
