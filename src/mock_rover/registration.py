"""LiDAR の各点に HSI の画素を対応させる。使うのは hsi, geometry, lidar だけ(正解は使わない)。

正解を作る scan.py / sensors.py の関数は使わない。画素は、geometry にある視線の向きの表から
最も近いものを探して求めるので、走査方式の式を知らない。
"""
import numpy as np
from scipy.spatial import cKDTree

WORKERS = -1  # 近傍探索に使うスレッド数(-1 = 全部)
SEEN, OCCLUDED, OUTSIDE, NO_DATA = 0, 1, 2, 3  # 写っている、隠れている、視野の外、HSI が無効


def register(hsi, geometry, lidar, options):
    """registered.npz の中身を返す。写っていない点の point_pixels は -1。"""
    points = lidar["xyz"] @ geometry["R_world_lidar"].T + geometry["t_world_lidar"]
    pixels, inside, rays = find_pixels(points, geometry)
    hidden = find_occluded(rays, point_spacing(lidar["xyz"]), options)

    status = np.full(len(points), SEEN, dtype=np.int8)
    status[~hsi["valid_mask"][pixels[:, 0], pixels[:, 1]]] = NO_DATA
    status[hidden] = OCCLUDED
    status[~inside] = OUTSIDE
    return {
        "points": points,
        "point_pixels": np.where((status == SEEN)[:, None], pixels, -1),
        "point_status": status,
    }


def find_pixels(points, geometry):
    """世界座標の点に最も近い視線の画素、視野の中か、その画素の視線の始点から見た点の位置。"""
    local = (points - geometry["t_world_hsi"]) @ geometry["R_world_hsi"]  # 各行に R の転置を掛ける
    directions = geometry["ray_directions_hsi"]
    origins = geometry["line_origins_hsi"]
    n_pixels, n_lines, _ = directions.shape
    tree = cKDTree(directions.reshape(-1, 3))

    # 始点はラインで決まり、ラインは始点で決まるので、変わらなくなるまで繰り返す
    rays = local - origins.mean(axis=0)
    line = None
    for _ in range(10):
        unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        _, index = tree.query(unit, workers=WORKERS)
        previous, (row, line) = line, np.unravel_index(index, (n_pixels, n_lines))
        rays = local - origins[line]
        if previous is not None and np.array_equal(previous, line):
            break

    # 最も近い視線からのずれを、隣の画素との間隔を 1 として測る。半画素を超えたら視野の外
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    offset = unit - directions[row, line]
    down = np.gradient(directions, axis=0)[row, line]
    right = np.gradient(directions, axis=1)[row, line]
    dd, rr, dr = [np.sum(a * b, axis=1) for a, b in [(down, down), (right, right), (down, right)]]
    od, orr = np.sum(offset * down, axis=1), np.sum(offset * right, axis=1)
    det = dd * rr - dr ** 2
    shift = np.stack([(od * rr - orr * dr) / det, (orr * dd - od * dr) / det], axis=1)
    # 向きは球面上にあるので、画像の内側でもわずかに 0.5 を超えうる。端の画素だけで判定する
    row_out = ((row == 0) & (shift[:, 0] < -0.5)) | ((row == n_pixels - 1) & (shift[:, 0] > 0.5))
    line_out = ((line == 0) & (shift[:, 1] < -0.5)) | ((line == n_lines - 1) & (shift[:, 1] > 0.5))
    return np.stack([row, line], axis=1), ~(row_out | line_out), rays


def point_spacing(xyz):
    """LiDAR から見た隣の点との角度 [rad] の中央値。"""
    unit = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    distance, _ = cKDTree(unit).query(unit, k=2, workers=WORKERS)
    return float(np.median(distance[:, 1]))


def find_occluded(rays, spacing, options):
    """HSI から見て、はっきり手前にある点に囲まれている点を「隠れている」とする。

    - 手前とみなす距離の差は、min_gap_m と min_inverse_gap * 距離^2 の大きいほう。
      高さ h から見た平らな地面では 1/距離 が角度に比例し、同じ角度の差でも遠いほど距離が開くため。
    - 「囲まれている」は、手前の点の方向の隙間が 180° 未満であること。平らな面では手前の点が
      片側にしかないので、斜めに見た地面を誤って隠れたとしない。物体の輪郭のすぐ外の点も残る。
    """
    distance = np.linalg.norm(rays, axis=1)
    unit = rays / distance[:, None]
    k = options["max_neighbors"]
    _, neighbor = cKDTree(unit).query(
        unit, k=k, distance_upper_bound=options["neighbor_radius_spacings"] * spacing, workers=WORKERS)
    exists = neighbor < len(rays)
    neighbor = np.where(exists, neighbor, 0)
    gap = np.maximum(options["min_gap_m"], options["min_inverse_gap"] * distance ** 2)
    front = exists & (distance[:, None] - distance[neighbor] > gap[:, None])

    hidden = np.zeros(len(rays), dtype=bool)
    index = np.flatnonzero(front.sum(axis=1) >= 3)
    if len(index) == 0:
        return hidden
    # 視線に垂直な 2 軸で、手前の点がどの方向にあるかを測る
    u = unit[index]
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(e1, u)
    delta = unit[neighbor[index]] - u[:, None]
    angle = np.arctan2(np.einsum("nkj,nj->nk", delta, e2), np.einsum("nkj,nj->nk", delta, e1))
    angle = np.sort(np.where(front[index], angle, np.inf), axis=1)
    count = front[index].sum(axis=1)
    with np.errstate(invalid="ignore"):
        steps = np.diff(angle, axis=1)
    steps = np.where(np.isfinite(steps), steps, 0)
    last = angle[np.arange(len(index)), count - 1]
    widest = np.maximum(steps.max(axis=1), angle[:, 0] + 2 * np.pi - last)
    hidden[index] = widest < np.pi
    return hidden
