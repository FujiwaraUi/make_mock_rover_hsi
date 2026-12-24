"""期待値は、実装の関数を使わず、手計算の式か別の方法で求める。"""
import os
import sys

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mock_rover.scan import SwingScan  # noqa: E402
from mock_rover.sensors import capture_hsi, capture_lidar, make_geometry, platform_rotation  # noqa: E402
from mock_rover.world import Box, Ground, Sphere, World  # noqa: E402

CONFIG = {
    "stations": {"T": {"row": 50, "col": 40, "azimuth_deg": 68}},
    "hsi": dict(height_m=1.5, swing_half_range_deg=30, n_lines=300, n_pixels=200, fov_deg=40,
                center_elevation_deg=-10),
    "lidar": dict(offset_m=[0, 0.2, 0], margin_deg=3, n_rays=20000, max_range_m=60),
}


def make_world(z, objects=()):
    rows, cols = np.indices(z.shape)
    spectra = np.stack([rows, cols], axis=-1).astype(np.float32)  # 画素の番号をスペクトルにする
    labels = (rows % 11 + 1).astype(np.int16)
    n = len(objects)
    return World(Ground(z, labels, spectra), [500, 600], objects, [7] * n,
                 [np.array([-5, -5], np.float32)] * n)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_flat_ground_matches_hand_formula():
    """平らな地面: 水平距離 = 1.5 / tan(俯角)。1 mm 以内。"""
    world = make_world(np.full((101, 121), 4.0))
    hsi, truth = capture_hsi(world, make_geometry(world, CONFIG, "T"))
    checked = 0
    for row in range(0, 200, 7):
        for line in range(0, 300, 11):
            elevation = 10 - 0.2 * (row + 0.5)
            azimuth = np.deg2rad(68 - 30 + 0.2 * (line + 0.5))
            if elevation >= 0:
                assert not hsi["valid_mask"][row, line]
                assert np.isnan(hsi["cube"][row, line]).all()
                continue
            r = 1.5 / np.tan(np.deg2rad(-elevation))
            x, y = 40 + r * np.sin(azimuth), 50 + r * np.cos(azimuth)
            if not (0 < x < 120 and 0 < y < 100):
                assert not hsi["valid_mask"][row, line]
                continue
            np.testing.assert_allclose(truth["hsi_xyz"][row, line], [x, y, 4.0], atol=1e-3)
            np.testing.assert_allclose(truth["hsi_distance"][row, line], np.hypot(r, 1.5), atol=1e-3)
            # スペクトルと物質は最も近い画素
            assert tuple(hsi["cube"][row, line]) == (100 - round(y), round(x))
            assert truth["hsi_material"][row, line] == (100 - round(y)) % 11 + 1
            checked += 1
    assert checked > 200


def test_image_orientation():
    """上の行ほど遠く、右のラインほど方位角が大きい(北向きなら東)。"""
    config = dict(CONFIG, stations={"T": {"row": 50, "col": 40, "azimuth_deg": 0}})
    world = make_world(np.zeros((101, 121)))
    _, truth = capture_hsi(world, make_geometry(world, config, "T"))
    xyz = truth["hsi_xyz"]
    assert xyz[199, 299, 0] > 40 > xyz[199, 0, 0]
    assert xyz[150, 150, 1] > xyz[199, 150, 1] > 50


def test_platform_axes():
    np.testing.assert_allclose(platform_rotation(90) @ [1, 0, 0], [1, 0, 0], atol=1e-12)  # 前 = 東
    np.testing.assert_allclose(platform_rotation(90) @ [0, 1, 0], [0, 1, 0], atol=1e-12)  # 左 = 北
    assert np.linalg.det(platform_rotation(68)) == pytest.approx(1)


def test_bilinear_ground_matches_dense_marching():
    """でこぼこの地面: 視線を細かく刻み、scipy の双一次補間と比べる。"""
    rng = np.random.RandomState(0)
    z = rng.uniform(0, 3, (30, 40))
    ground = make_world(z).ground
    surface = RegularGridInterpolator((np.arange(30), np.arange(40)), z[::-1])
    n = 400
    o = np.stack([rng.uniform(5, 34, n), rng.uniform(5, 24, n), rng.uniform(3.1, 5, n)], axis=1)
    o[:100, :2] = np.rint(o[:100, :2])  # 画素の中心(マスの境界)から出る場合も含める
    d = unit(np.stack([rng.normal(size=n), rng.normal(size=n), rng.uniform(-1, 0.1, n)], axis=1))
    got = ground.intersect(o, d, np.inf)
    t = np.arange(0, 60, 0.002)
    n_hit = 0
    for i in range(n):
        p = o[i] + t[:, None] * d[i]
        inside = (p[:, 0] >= 0) & (p[:, 0] <= 39) & (p[:, 1] >= 0) & (p[:, 1] <= 29)
        end = len(t) if inside.all() else np.argmin(inside)
        below = p[:end, 2] < surface(p[:end, [1, 0]])
        if below.any():
            n_hit += 1
            # かすめる視線は刻みの間で見落とすことがあるので、実装が手前でも面の上なら正しい
            first = t[np.argmax(below)]
            assert got[i] <= first + 1e-9
            q = o[i] + got[i] * d[i]
            assert abs(q[2] - surface(q[[1, 0]])[0]) < 1e-9
            before = t[:end][t[:end] < got[i] - 0.002]
            assert not below[:len(before)].any()
        elif np.isfinite(got[i]):
            q = o[i] + got[i] * d[i]
            assert abs(q[2] - surface(q[[1, 0]])[0]) < 1e-9
    assert n_hit > 200


def test_box_and_sphere_by_hand():
    box = Box([10, 0, 1], [2, 4, 2], yaw_deg=90)  # 辺 1 が東向き → 手前の面は x = 9
    o = np.array([[0, 0, 1.0], [0, 1.9, 1.0], [0, 2.1, 1.0], [20, 0, 1.0]])
    d = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1.0, 0, 0]])
    np.testing.assert_allclose(box.intersect(o, d), [9, 9, np.inf, np.inf])
    turned = Box([10, 0, 1], [2, 2, 2], yaw_deg=45)
    np.testing.assert_allclose(turned.intersect(o[:1], d[:1]), 10 - np.sqrt(2))
    # 中心から 0.6 ずれた半径 1 の球 → 手前へ 0.8
    np.testing.assert_allclose(Sphere([10, 0.6, 1], 1).intersect(o[:1], d[:1]), 9.2)


def test_shadow_behind_box():
    """高さ 1 の箱を高さ 1.5 から見ると、上端を通る視線は箱の奥の辺の 3 倍の距離で地面に着く。"""
    config = dict(CONFIG, stations={"T": {"row": 50, "col": 40, "azimuth_deg": 0}})
    box = Box([40, 56, 0.5], [2, 4, 1], yaw_deg=0)  # y = 55〜57
    world = make_world(np.zeros((101, 121)), [box])
    _, truth = capture_hsi(world, make_geometry(world, config, "T"))
    line = 150
    ids, y = truth["hsi_object_id"][:, line], truth["hsi_xyz"][:, line, 1] - 50
    ground = y[ids == 0]
    assert (ids == 1).sum() > 20
    assert not ((ground > 5 + 1e-9) & (ground < 21)).any()  # 7 m x 3 = 21 m まで物陰
    assert ground[ground > 5].min() < 23 and ground[ground < 5].max() > 4.8


def test_scan_pixel_of_is_inverse_of_rays():
    scan = SwingScan(30, 300, 200, 40, -10)
    _, directions = scan.rays()
    rows, lines = np.indices((200, 300))
    pixels = scan.pixel_of(directions.reshape(-1, 3) * 7.0)
    np.testing.assert_array_equal(pixels, np.stack([rows.ravel(), lines.ravel()], axis=1))


def test_lidar_truth():
    box = Box([44, 53, 0.5], [0.6, 0.6, 1], yaw_deg=10)
    world = make_world(np.zeros((101, 121)), [box])
    geometry = make_geometry(world, CONFIG, "T")
    # 方位角 68° の左 0.2 m
    a = np.deg2rad(68)
    np.testing.assert_allclose(geometry["t_world_lidar"],
                               [40 - 0.2 * np.cos(a), 50 + 0.2 * np.sin(a), 1.5])
    lidar, truth = capture_lidar(world, geometry, CONFIG)
    world_xyz = lidar["xyz"] @ geometry["R_world_lidar"].T + geometry["t_world_lidar"]
    np.testing.assert_allclose(world_xyz, truth["lidar_xyz"], atol=1e-9)
    assert np.linalg.norm(lidar["xyz"], axis=1).max() <= 60 + 1e-9
    assert truth["lidar_occluded"].sum() > 0

    # 見える点の画素は、HSI の全画素の向きと総当たりで比べて最も近いものと一致する(境界の 1 画素は許す)
    index = np.flatnonzero(truth["lidar_pixels"][:, 0] >= 0)[::97]
    v = unit(world_xyz[index] - geometry["t_world_hsi"])
    rays = (geometry["ray_directions_hsi"] @ geometry["R_world_hsi"].T).reshape(-1, 3)
    best = np.stack(np.unravel_index(np.argmax(v @ rays.T, axis=1), (200, 300)), axis=1)
    assert np.abs(best - truth["lidar_pixels"][index]).max() <= 1
