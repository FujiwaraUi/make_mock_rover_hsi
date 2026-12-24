"""HSI と LiDAR の撮影。センサのデータと正解を別の辞書で返す。"""
import numpy as np

from .scan import SwingScan, directions_from_angles
from .world import station_xy

VISIBLE_TOLERANCE_M = 1e-4  # HSI から LiDAR の点が見えるかの判定。計算誤差の分だけ


def platform_rotation(azimuth_deg):
    """台座座標(x = 前、y = 左、z = 上)から世界座標への回転行列。"""
    a = np.deg2rad(azimuth_deg)
    return np.array([[np.sin(a), -np.cos(a), 0],
                     [np.cos(a), np.sin(a), 0],
                     [0, 0, 1]])


def make_scan(config):
    return SwingScan(**{k: v for k, v in config["hsi"].items() if k != "height_m"})


def make_geometry(world, config, station_name):
    """位置合わせに渡す姿勢。世界座標 = R @ カメラ座標 + t。"""
    station = config["stations"][station_name]
    x, y = station_xy(world.ground, station)
    z = float(world.ground.height(np.array(x), np.array(y))) + config["hsi"]["height_m"]
    rotation = platform_rotation(station["azimuth_deg"])
    position = np.array([x, y, z])
    origins, directions = make_scan(config).rays()
    return {
        "R_world_hsi": rotation,
        "t_world_hsi": position,
        "line_origins_hsi": origins,
        "ray_directions_hsi": directions,
        "R_world_lidar": rotation,
        "t_world_lidar": position + rotation @ np.asarray(config["lidar"]["offset_m"], float),
    }


def capture_hsi(world, geometry):
    n_pixels, n_lines, _ = geometry["ray_directions_hsi"].shape
    R, t = geometry["R_world_hsi"], geometry["t_world_hsi"]
    origins = np.broadcast_to(geometry["line_origins_hsi"] @ R.T + t, (n_pixels, n_lines, 3))
    directions = geometry["ray_directions_hsi"] @ R.T
    hit = world.cast(origins.reshape(-1, 3), directions.reshape(-1, 3))
    shape = (n_pixels, n_lines)
    data = {
        "cube": hit.spectrum.reshape(shape + (-1,)),
        "wavelengths": world.wavelengths,
        "valid_mask": np.isfinite(hit.distance).reshape(shape),
    }
    truth = {
        "hsi_xyz": hit.position.reshape(shape + (3,)),
        "hsi_material": hit.material.reshape(shape),
        "hsi_object_id": hit.object_id.reshape(shape),
        "hsi_distance": np.where(np.isfinite(hit.distance), hit.distance, np.nan).reshape(shape),
    }
    return data, truth


def lidar_directions(config):
    """HSI の視野を margin だけ広げた範囲を、等しい角度の間隔で測る。"""
    h, li = config["hsi"], config["lidar"]
    width = 2.0 * (h["swing_half_range_deg"] + li["margin_deg"])
    height = h["fov_deg"] + 2.0 * li["margin_deg"]
    step = np.sqrt(width * height / li["n_rays"])
    n_b, n_e = int(round(width / step)), int(round(height / step))
    bearing = ((np.arange(n_b) + 0.5) / n_b - 0.5) * width
    elevation = h["center_elevation_deg"] + (0.5 - (np.arange(n_e) + 0.5) / n_e) * height
    e, b = np.meshgrid(np.deg2rad(elevation), np.deg2rad(bearing), indexing="ij")
    return directions_from_angles(b, e).reshape(-1, 3)


def capture_lidar(world, geometry, config):
    R, t = geometry["R_world_lidar"], geometry["t_world_lidar"]
    local = lidar_directions(config)
    hit = world.cast(np.broadcast_to(t, local.shape), local @ R.T,
                     config["lidar"]["max_range_m"], with_spectrum=False)
    ok = np.isfinite(hit.distance)
    data = {"xyz": local[ok] * hit.distance[ok, None]}
    pixels, occluded = true_pixels(world, geometry, make_scan(config), hit.position[ok])
    truth = {
        "lidar_xyz": hit.position[ok],
        "lidar_material": hit.material[ok],
        "lidar_object_id": hit.object_id[ok],
        "lidar_pixels": pixels,
        "lidar_occluded": occluded,
    }
    return data, truth


def true_pixels(world, geometry, scan, points):
    """世界座標の点を見る HSI の画素と、視野の中だが何かに隠れているかどうか。

    隠れた点と視野の外の点の画素は -1。
    """
    R, t = geometry["R_world_hsi"], geometry["t_world_hsi"]
    pixels = scan.pixel_of((points - t) @ R)
    index = np.flatnonzero(pixels[:, 0] >= 0)
    # 走査方式によっては始点がラインごとに違うので、ラインごとの始点を使う
    origins = geometry["line_origins_hsi"][pixels[index, 1]] @ R.T + t
    to_point = points[index] - origins
    distance = np.linalg.norm(to_point, axis=1)
    hit = world.cast(origins, to_point / distance[:, None], with_spectrum=False)
    hidden = hit.distance < distance - VISIBLE_TOLERANCE_M
    occluded = np.zeros(len(points), dtype=bool)
    occluded[index[hidden]] = True
    pixels[occluded] = -1
    return pixels, occluded
