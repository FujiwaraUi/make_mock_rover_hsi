"""段階 4: 誤差を加えて位置合わせをし、正解と比べる。

使い方: python scripts/run_errors.py [configs/default.yaml]   (先に simulate.py を実行する)
結果は 1 回・1 地点・1 グループを 1 行として errors.csv に保存する。
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # 並列はプロセスで行う
import csv
import json
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mock_rover import registration  # noqa: E402
from mock_rover.errors import apply_errors, draw_combined, draw_fixed  # noqa: E402
from mock_rover.evaluate import point_errors, summarize  # noqa: E402

registration.WORKERS = 1
CONFIG, DATA = None, {}


def load(folder, name):
    with np.load(os.path.join(folder, name + ".npz")) as f:
        return {k: f[k] for k in f.files}


def start(config):
    global CONFIG
    CONFIG = config
    out = os.path.join(config["output_root"], config["name"])
    for name in config["stations"]:
        folder = os.path.join(out, name)
        DATA[name] = {k: load(folder, k) for k in ("geometry", "lidar", "truth")}
        with np.load(os.path.join(folder, "hsi.npz")) as f:
            DATA[name]["hsi"] = {"valid_mask": f["valid_mask"]}  # 位置合わせに要るのはこれだけ


def run(job):
    kind, size, seed, station = job
    data, c = DATA[station], CONFIG["errors"]
    # 同じ種なら、誤差の種類・大きさ・地点によらず同じ乱数の並びから始める
    rng = np.random.RandomState(seed)
    if kind == "none":
        error = {}
    elif kind == "combined":
        error = draw_combined(c["combined"]["sigma"], size, rng)
    else:
        error = draw_fixed(kind, size, rng)
    pixel_step = CONFIG["hsi"]["fov_deg"] / CONFIG["hsi"]["n_pixels"]
    line_step = 2.0 * CONFIG["hsi"]["swing_half_range_deg"] / CONFIG["hsi"]["n_lines"]
    assert abs(pixel_step - line_step) < 1e-9  # ずれを 1 つの「画素」の単位で表すため
    given, lidar = apply_errors(data["geometry"], data["lidar"], error,
                                line_step / c["line_period_s"], rng)
    registered = registration.register(data["hsi"], given, lidar, CONFIG["registration"])
    e = point_errors(registered, given, data["geometry"], data["truth"], pixel_step, c["edge_pixels"])
    drawn = json.dumps({k: np.round(v, 6).tolist() for k, v in error.items()})
    return [dict(kind=kind, size=size, seed=seed, station=station, drawn=drawn, **row)
            for row in summarize(e, c["distance_bins_m"])]


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs/default.yaml")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    c = config["errors"]
    cases = [(k, s) for k, sizes in c["levels"].items() for s in sizes]
    cases += [("combined", s) for s in c["combined"]["scales"]]
    jobs = [("none", 0.0, 0, st) for st in config["stations"]]
    jobs += [(k, s, seed, st) for k, s in cases for seed in c["seeds"] for st in config["stations"]]
    out = os.path.join(config["output_root"], config["name"], "stage4")
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(config_path, os.path.join(out, "config.yaml"))

    began = time.time()
    with Pool(max(1, os.cpu_count() // 2), start, (config,)) as pool:
        rows = [row for result in pool.imap(run, jobs, chunksize=4) for row in result]
    with open(os.path.join(out, "errors.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("%d 回、%.0f 秒。保存先: %s" % (len(jobs), time.time() - began, out))


if __name__ == "__main__":
    main()
