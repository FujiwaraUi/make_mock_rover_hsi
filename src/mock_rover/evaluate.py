"""位置合わせの結果を正解と比べる。"""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from .registration import OCCLUDED, NO_DATA, OUTSIDE


def ratio(a, b):
    return float(a) / b if b else float("nan")


def evaluate(registered, truth):
    pixels, status = registered["point_pixels"], registered["point_status"]
    true_pixels, occluded = truth["lidar_pixels"], truth["lidar_occluded"]
    visible = true_pixels[:, 0] >= 0
    in_view = visible | occluded
    said_hidden = status == OCCLUDED

    both = visible & (pixels[:, 0] >= 0)
    error = np.abs(pixels[both] - true_pixels[both]).max(axis=1)  # 行と列のずれの大きいほう
    tp = int((said_hidden & occluded).sum())
    fp = int((said_hidden & visible).sum())
    fn = int((~said_hidden & occluded).sum())
    seen_material = truth["hsi_material"][pixels[both, 0], pixels[both, 1]]
    return {
        "n_points": len(pixels),
        "n_compared": int(both.sum()),
        "same_pixel": ratio((error == 0).sum(), both.sum()),
        "max_pixel_error": int(error.max()),
        "n_over_1_pixel": int((error > 1).sum()),
        "hidden_true": int(occluded.sum()),
        "hidden_tp": tp, "hidden_fp": fp, "hidden_fn": fn,
        "hidden_precision": ratio(tp, tp + fp),
        "hidden_recall": ratio(tp, tp + fn),
        "visible_precision": ratio((visible & (pixels[:, 0] >= 0)).sum(), (pixels[:, 0] >= 0).sum()),
        "visible_recall": ratio(both.sum(), visible.sum()),
        "fov_disagree": int(((status == OUTSIDE) == in_view).sum()),
        "n_no_data": int((status == NO_DATA).sum()),
        "material_mismatch": ratio((seen_material != truth["lidar_material"][both]).sum(), both.sum()),
    }


def angles(vectors):
    """カメラ座標のベクトルの、右回りの方位と仰角 [deg]。"""
    x, y, z = np.moveaxis(vectors, -1, 0)
    return np.stack([np.rad2deg(np.arctan2(-y, x)), np.rad2deg(np.arctan2(z, np.hypot(x, y)))], -1)


def near_object_edge(object_id, width):
    """追加した物体の輪郭から width 画素以内の画素。"""
    size = 2 * width + 1
    high, low = maximum_filter(object_id, size), minimum_filter(object_id, size)
    return (high > 0) & (high != low)


def point_errors(registered, given, true_geometry, truth, pixel_step_deg, edge_pixels):
    """実際に見えていて、画素が割り当てられた点ごとの誤差。

    pixel:  割り当てた画素の、実際の写る場所からのずれ [画素]。画素の丸めは含まない
    map:    点の世界座標のずれ [m]
    source: 点の実際の場所と、割り当てた画素が実際に見ている場所の距離 [m]。丸めを含む
    """
    pixels = registered["point_pixels"]
    visible = truth["lidar_pixels"][:, 0] >= 0
    use = visible & (pixels[:, 0] >= 0)
    row, line = pixels[use].T
    true_xyz, given_xyz = truth["lidar_xyz"][use], registered["points"][use]

    def in_camera(xyz, g):
        return (xyz - g["t_world_hsi"]) @ g["R_world_hsi"] - g["line_origins_hsi"][line]
    # 点は、渡された値の上では画素の中心から inside だけ離れて見える。
    # 実際には、画素の中心から actual だけ離れている。差が位置合わせの誤差
    inside = angles(in_camera(given_xyz, given)) - angles(given["ray_directions_hsi"][row, line])
    local = in_camera(true_xyz, true_geometry)
    actual = angles(local) - angles(true_geometry["ray_directions_hsi"][row, line])
    edge = near_object_edge(truth["hsi_object_id"], edge_pixels)
    true_row, true_line = truth["lidar_pixels"][use].T
    return {
        "pixel": np.linalg.norm(inside - actual, axis=1) / pixel_step_deg,
        "map": np.linalg.norm(given_xyz - true_xyz, axis=1),
        "source": np.linalg.norm(truth["hsi_xyz"][row, line] - true_xyz, axis=1),
        "wrong_material": truth["hsi_material"][row, line] != truth["lidar_material"][use],
        "distance": np.linalg.norm(local, axis=1),
        "edge": edge[true_row, true_line],
        "lost": 1 - ratio(use.sum(), visible.sum()),
    }


def summarize(e, distance_bins):
    """全体、縁の近く / それ以外、距離別の行を返す。"""
    groups = [("all", np.ones(len(e["pixel"]), bool)), ("edge", e["edge"]), ("not_edge", ~e["edge"])]
    for low, high in zip(distance_bins[:-1], distance_bins[1:]):
        groups.append(("%g-%gm" % (low, high), (e["distance"] >= low) & (e["distance"] < high)))
    rows = []
    for name, mask in groups:
        row = {"group": name, "n": int(mask.sum())}
        for key in ("pixel", "map", "source"):
            row[key + "_median"], row[key + "_p95"] = (
                np.percentile(e[key][mask], [50, 95]) if mask.any() else (np.nan, np.nan))
        row["wrong_material"] = e["wrong_material"][mask].mean() if mask.any() else np.nan
        row["lost"] = e["lost"] if name == "all" else np.nan
        rows.append(row)
    return rows
