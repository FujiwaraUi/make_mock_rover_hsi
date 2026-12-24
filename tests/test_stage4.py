"""誤差の入れ方と評価のテスト。期待値は手計算。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from mock_rover.errors import apply_errors, draw_fixed, rotation  # noqa: E402
from mock_rover.evaluate import near_object_edge, point_errors  # noqa: E402
from mock_rover.registration import register  # noqa: E402
from mock_rover.sensors import capture_hsi, capture_lidar, make_geometry  # noqa: E402
from test_stage1 import CONFIG, make_world  # noqa: E402

OPTIONS = dict(neighbor_radius_spacings=2.0, max_neighbors=24, min_gap_m=0.1, min_inverse_gap=0.003)
RATE = 4.0  # 首振りの速さ [deg/s]


@pytest.fixture(scope="module")
def flat():
    world = make_world(np.zeros((101, 121)))
    geometry = make_geometry(world, CONFIG, "T")
    hsi, truth = capture_hsi(world, geometry)
    lidar, lidar_truth = capture_lidar(world, geometry, CONFIG)
    return hsi, geometry, lidar, dict(truth, **lidar_truth)


def measure(flat, error, seed=0):
    hsi, geometry, lidar, truth = flat
    given, noisy = apply_errors(geometry, lidar, error, RATE, np.random.RandomState(seed))
    return point_errors(register(hsi, given, noisy, OPTIONS), given, geometry, truth, 0.2, 2)


def test_rotation_directions():
    # 右(= y が負)へ 90°、上へ 90°
    np.testing.assert_allclose(rotation(90, 0) @ [1, 0, 0], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(rotation(0, 90) @ [1, 0, 0], [0, 0, 1], atol=1e-12)


def test_no_error_gives_zero(flat):
    e = measure(flat, {})
    assert e["pixel"].max() < 1e-6 and e["map"].max() < 1e-9


def test_mount_azimuth_and_time_shift_by_hand(flat):
    """0.3° = 1.5 画素。0.075 秒 x 4°/s = 0.3° も同じ。点の世界座標は動かない。"""
    for error in ({"mount_azimuth_deg": 0.3}, {"time_offset_s": 0.075}, {"time_offset_s": -0.075}):
        e = measure(flat, error)
        np.testing.assert_allclose(e["pixel"], 1.5, atol=1e-6)
        assert e["map"].max() < 1e-9


def test_platform_azimuth_moves_points_but_not_pixels(flat):
    """台座ごと回ると画素はずれず、点は 弦 = 2 r sin(θ/2) だけ動く(r = HSI からの水平距離)。"""
    e = measure(flat, {"platform_azimuth_deg": 1.0})
    assert e["pixel"].max() < 1e-6
    r = np.sqrt(e["distance"] ** 2 - 1.5 ** 2)
    np.testing.assert_allclose(e["map"], 2 * r * np.sin(np.deg2rad(0.5)), atol=1e-9)


def test_platform_position_moves_points_equally(flat):
    e = measure(flat, {"platform_position_m": np.array([0.3, 0.4, 0.0])})
    assert e["pixel"].max() < 1e-6
    np.testing.assert_allclose(e["map"], 0.5, atol=1e-9)


def test_mount_position_shrinks_with_distance(flat):
    """上へ 0.05 m の誤差: 仰角のずれを、高さと水平距離から直接計算する。"""
    e = measure(flat, {"mount_position_m": np.array([0, 0, 0.05])})
    r = np.sqrt(e["distance"] ** 2 - 1.5 ** 2)
    expected = np.rad2deg(np.arctan(1.5 / r) - np.arctan(1.45 / r)) / 0.2
    np.testing.assert_allclose(e["pixel"], expected, atol=1e-6)


def test_noise_levels(flat):
    # ラインごとの誤差 0.1° = 0.5 画素。正規分布の絶対値の中央値は 0.674 倍
    e = measure(flat, {"swing_sigma_deg": 0.1})
    assert np.median(e["pixel"]) == pytest.approx(0.674 * 0.5, rel=0.25)
    e = measure(flat, {"range_sigma_m": 0.02})
    assert np.median(e["map"]) == pytest.approx(0.674 * 0.02, rel=0.05)


def test_draw_keeps_size():
    rng = np.random.RandomState(0)
    assert np.linalg.norm(draw_fixed("mount_position_m", 0.1, rng)["mount_position_m"]) == pytest.approx(0.1)
    assert draw_fixed("platform_position_m", 0.1, rng)["platform_position_m"][2] == 0
    assert abs(draw_fixed("mount_azimuth_deg", 0.2, rng)["mount_azimuth_deg"]) == 0.2


def test_near_object_edge():
    ids = np.zeros((20, 20), int)
    ids[5:15, 5:15] = 3
    ids[0, :] = -1  # 空との境目は物体の縁ではない
    edge = near_object_edge(ids, 2)
    assert edge[10, 5] and edge[10, 6] and edge[10, 4] and edge[10, 3]
    assert not edge[10, 7] and not edge[10, 2] and not edge[1, 10]
