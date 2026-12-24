"""位置合わせに渡す geometry と lidar に誤差を加える。HSI のデータと正解は変えない。

誤差は辞書で表す。角度 [deg]、位置 [m](台座座標のベクトル)、時刻 [s]、標準偏差。
"""
import numpy as np

VECTORS = {"platform_position_m": 2, "mount_position_m": 3}  # 向きを持つ誤差と次元
SIGMAS = ("swing_sigma_deg", "range_sigma_m")                # 値そのものが標準偏差


def draw_fixed(kind, size, rng):
    """大きさ size の誤差を 1 つ。符号か向きだけを乱数で決める。"""
    if kind in SIGMAS:
        return {kind: size}
    if kind in VECTORS:
        v = rng.normal(size=VECTORS[kind])
        v = size * v / np.linalg.norm(v)
        return {kind: np.append(v, [0.0] * (3 - len(v)))}
    return {kind: size * rng.choice([-1.0, 1.0])}


def draw_combined(sigma, scale, rng):
    """全部の誤差を正規分布から同時に引く。位置の sigma は軸ごと。"""
    error = {}
    for kind, s in sigma.items():
        if kind in SIGMAS:
            error[kind] = s * scale
        elif kind in VECTORS:
            v = rng.normal(0, s * scale, VECTORS[kind])
            error[kind] = np.append(v, [0.0] * (3 - len(v)))
        else:
            error[kind] = rng.normal(0, s * scale)
    return error


def rotation(azimuth_deg, elevation_deg):
    """前 = x、左 = y、上 = z の座標で、右へ azimuth、上へ elevation だけ向きを変える行列。"""
    a, e = np.deg2rad(-azimuth_deg), np.deg2rad(-elevation_deg)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    tilt = np.array([[np.cos(e), 0, np.sin(e)], [0, 1, 0], [-np.sin(e), 0, np.cos(e)]])
    return turn @ tilt


def apply_errors(geometry, lidar, error, swing_rate_deg_s, rng):
    """誤差を加えた geometry と lidar の写しを返す。"""
    g = {k: np.array(v) for k, v in geometry.items()}
    R, t = geometry["R_world_hsi"], geometry["t_world_hsi"]
    # 台座座標は HSI カメラの正しい座標系と同じ。LiDAR の位置と向きを台座から見た値に直す
    offset = R.T @ (geometry["t_world_lidar"] - t)
    lidar_in_platform = R.T @ geometry["R_world_lidar"]

    platform = R @ rotation(error.get("platform_azimuth_deg", 0),
                            error.get("platform_elevation_deg", 0))
    g["t_world_hsi"] = t + R @ np.asarray(error.get("platform_position_m", np.zeros(3)))
    g["t_world_lidar"] = g["t_world_hsi"] + platform @ (
        offset + np.asarray(error.get("mount_position_m", np.zeros(3))))
    g["R_world_lidar"] = platform @ lidar_in_platform
    g["R_world_hsi"] = platform @ rotation(error.get("mount_azimuth_deg", 0),
                                           error.get("mount_elevation_deg", 0))

    # 首振り角の誤差。右回りを正とし、ラインの向きを台座の鉛直軸まわりに回す
    n_lines = len(g["line_origins_hsi"])
    swing = np.full(n_lines, error.get("time_offset_s", 0) * swing_rate_deg_s)
    if "swing_sigma_deg" in error:
        swing = swing + rng.normal(0, error["swing_sigma_deg"], n_lines)
    if swing.any():
        turns = np.stack([rotation(s, 0) for s in swing])
        g["ray_directions_hsi"] = np.einsum("lij,plj->pli", turns, g["ray_directions_hsi"])

    xyz = lidar["xyz"]
    if "range_sigma_m" in error:
        distance = np.linalg.norm(xyz, axis=1, keepdims=True)
        xyz = xyz * (1 + rng.normal(0, error["range_sigma_m"], distance.shape) / distance)
    return g, {"xyz": xyz}
