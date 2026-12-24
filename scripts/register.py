"""段階 2: 保存した hsi / geometry / lidar から位置合わせをし、そのあとで正解と比べる。

使い方: python scripts/register.py [configs/default.yaml]   (先に simulate.py を実行する)
"""
import json
import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mock_rover import figures  # noqa: E402
from mock_rover.evaluate import evaluate  # noqa: E402
from mock_rover.registration import register  # noqa: E402


def load(folder, name):
    with np.load(os.path.join(folder, name + ".npz")) as f:
        return {k: f[k] for k in f.files}


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs/default.yaml")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out = os.path.join(config["output_root"], config["name"])
    with open(os.path.join(out, "registration_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config["registration"], f)

    results, scores = {}, {}
    for name in config["stations"]:
        folder = os.path.join(out, name)
        start = time.time()
        hsi, geometry = load(folder, "hsi"), load(folder, "geometry")
        registered = register(hsi, geometry, load(folder, "lidar"), config["registration"])
        np.savez_compressed(os.path.join(folder, "registered.npz"), **registered)
        seconds = time.time() - start

        truth = load(folder, "truth")  # 正解を読むのは評価だけ
        s = scores[name] = evaluate(registered, truth)
        results[name] = (geometry, hsi, truth, registered)
        print("%s (%.1f 秒): %s" % (name, seconds, json.dumps(s)))
    with open(os.path.join(out, "scores_stage2.json"), "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    figures.occlusion(config, results, os.path.join(out, "figures", "4_occlusion.png"))
    figures.truth_vs_registration(
        config, results, os.path.join(out, "figures", "4a_truth_vs_registration.png"))
    figures.truth_vs_registration_3d(
        config, results, os.path.join(out, "figures", "4b_truth_vs_registration_3d.png"))
    figures.truth_vs_registration_3d(
        config, results, os.path.join(out, "figures", "4c_colored_points_3d.png"), marks=False)
    figures.reflectance_3d(config, results, os.path.join(out, "figures", "4d_reflectance_3d.png"))


if __name__ == "__main__":
    main()
