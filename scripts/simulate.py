"""段階 1: 誤差なしの模擬データを作って保存する。

使い方: python scripts/simulate.py [configs/default.yaml]
"""
import os
import shutil
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mock_rover import figures  # noqa: E402
from mock_rover.sensors import capture_hsi, capture_lidar, make_geometry  # noqa: E402
from mock_rover.world import build_world  # noqa: E402


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs/default.yaml")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out = os.path.join(config["output_root"], config["name"])
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(config_path, os.path.join(out, "config.yaml"))

    world, filled = build_world(config)
    np.savez_compressed(os.path.join(out, "world_info.npz"), filled_elevation_mask=filled)
    results = {}
    for name in config["stations"]:
        start = time.time()
        geometry = make_geometry(world, config, name)
        hsi, truth = capture_hsi(world, geometry)
        lidar, lidar_truth = capture_lidar(world, geometry, config)
        truth.update(lidar_truth)
        folder = os.path.join(out, name)
        os.makedirs(folder, exist_ok=True)
        for file_name, arrays in [("hsi", hsi), ("geometry", geometry),
                                  ("lidar", lidar), ("truth", truth)]:
            np.savez_compressed(os.path.join(folder, file_name + ".npz"), **arrays)
        results[name] = (geometry, hsi, truth)

        d = truth["hsi_distance"]
        print("%s: HSI 有効 %.1f%%  距離 %.2f〜%.1f m  LiDAR %d 点  見える %d  隠れ %d  視野外 %d  (%.0f 秒)" % (
            name, 100 * hsi["valid_mask"].mean(), np.nanmin(d), np.nanmax(d), len(lidar["xyz"]),
            (truth["lidar_pixels"][:, 0] >= 0).sum(), truth["lidar_occluded"].sum(),
            ((truth["lidar_pixels"][:, 0] < 0) & ~truth["lidar_occluded"]).sum(),
            time.time() - start))
        for i in np.unique(truth["hsi_object_id"]):
            if i > 0:
                print("   物体 %d: HSI %d 画素, LiDAR %d 点" % (
                    i, (truth["hsi_object_id"] == i).sum(), (truth["lidar_object_id"] == i).sum()))

    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    figures.plan_view(world, config, results, os.path.join(fig_dir, "1_plan_view.png"))
    figures.pseudo_rgb(config, results, os.path.join(fig_dir, "2_pseudo_rgb.png"))
    figures.distance(config, results, os.path.join(fig_dir, "3_distance.png"))
    print("保存先:", out)


if __name__ == "__main__":
    main()
