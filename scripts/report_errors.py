"""段階 4 の結果 (stage4/errors.csv) から、許容範囲の表と図を作る。

使い方: python scripts/report_errors.py [configs/default.yaml]   (先に run_errors.py を実行する)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mock_rover.errors import apply_errors  # noqa: E402
from mock_rover.figures import _rgb  # noqa: E402  (日本語フォントの設定も読み込む)
from mock_rover.registration import register  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#0b0b0b", "#666666"
NAMES = {
    "platform_azimuth_deg": ("台座の方位のずれ", "°"),
    "platform_elevation_deg": ("台座の仰角のずれ", "°"),
    "platform_position_m": ("地点の位置のずれ", "m"),
    "mount_azimuth_deg": ("HSI–LiDAR 間の方位のずれ", "°"),
    "mount_elevation_deg": ("HSI–LiDAR 間の仰角のずれ", "°"),
    "mount_position_m": ("HSI–LiDAR 間の位置のずれ", "m"),
    "swing_sigma_deg": ("首振り角のばらつき(標準偏差)", "°"),
    "time_offset_s": ("時刻のずれ", "秒"),
    "range_sigma_m": ("LiDAR の距離のノイズ(標準偏差)", "m"),
    "combined": ("全部の組み合わせ", "倍"),
}
PIXEL_KINDS = [k for k in NAMES if not k.startswith("platform")]


def curve(data, kind, group, column):
    """大きさごとの、種の平均・最小・最大(先に 3 地点を平均する)。大きさ 0 = 誤差なし。"""
    d = data[(data["group"] == group) & data["kind"].isin([kind, "none"])]
    by_seed = d.groupby(["size", "seed"])[column].mean()
    return by_seed.groupby(level=0).agg(["mean", "min", "max"])


def limit(c, threshold):
    """平均の折れ線が初めて threshold を超える大きさ。調べた範囲で超えなければ None。"""
    x, y = c.index.values, c["mean"].values
    over = np.flatnonzero(y > threshold)
    if len(over) == 0:
        return None
    i = over[0]
    return x[i - 1] + (threshold - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])


def tolerance_table(data, tol):
    base = curve(data, "none", "edge", "wrong_material")["mean"].iloc[0]
    rows = []
    for kind, (label, unit) in NAMES.items():
        top = data.loc[data["kind"] == kind, "size"].max()
        row = {"誤差": label, "単位": unit}
        for title, group, column, threshold in [
                ("画素のずれ", "all", "pixel_p95", tol["pixel_p95"]),
                ("物体の縁の物質", "edge", "wrong_material", base + tol["edge_material_increase"]),
                ("失う点", "all", "lost", tol["lost"]),
                ("世界座標", "all", "map_p95", tol["map_p95_m"])]:
            v = limit(curve(data, kind, group, column), threshold)
            row[title] = "> %g" % top if v is None else "%.2g" % v
        rows.append(row)
    return pd.DataFrame(rows)


def panels(data, kinds, series, ylabel, title, path, line=None, percent=False, top=None):
    """誤差の種類ごとの小さな図。series = [(グループ, 列, 名前, 色)]。帯は種による最小〜最大。"""
    rows = int(np.ceil((len(kinds) + 1) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(19, 4.3 * rows + 0.8), sharey=True, squeeze=False)
    k = 100 if percent else 1
    for ax, kind in zip(axes.flat, kinds):
        for group, column, name, color in series:
            c = curve(data, kind, group, column) * k
            ax.fill_between(c.index, c["min"], c["max"], color=color, alpha=0.18, lw=0)
            ax.plot(c.index, c["mean"], "-o", color=color, lw=2, ms=6, mec="white", label=name)
        if line is not None:
            ax.axhline(line[0], color=MUTED, lw=1.2, ls="--", label=line[1])
        ax.set_title(NAMES[kind][0], fontsize=13, color=INK)
        ax.set_xlabel("大きさ [%s]" % NAMES[kind][1])
        ax.set_xlim(left=0)
        ax.grid(color="#e4e4e4", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    # 縦軸は全部の図で共通。top を超える部分は省略し、題名にそう書く
    axes[0, 0].set_ylim(0, top)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    rest = axes.flat[len(kinds):]
    for ax in rest:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    rest[0].legend(handles, labels, loc="center left", fontsize=13, frameon=False)
    rest[0].text(0.02, 0.12, "点 = %d 個の種と 3 地点の平均\n帯 = 種による最小〜最大"
                 % data.loc[data["kind"] != "none", "seed"].nunique(), fontsize=11, color=MUTED,
                 transform=rest[0].transAxes)
    fig.suptitle(title, fontsize=16, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def distance_table(data, config, path):
    """代表的な大きさでの、距離ごとの値。濃いほど大きい。"""
    bins = config["errors"]["distance_bins_m"]
    groups = ["%g-%gm" % b for b in zip(bins[:-1], bins[1:])]
    chosen = [("none", 0.0), ("platform_azimuth_deg", 0.5), ("platform_elevation_deg", 0.5),
              ("platform_position_m", 0.2), ("mount_azimuth_deg", 0.2), ("mount_elevation_deg", 0.2),
              ("mount_position_m", 0.05), ("swing_sigma_deg", 0.2), ("time_offset_s", 0.05),
              ("range_sigma_m", 0.05), ("combined", 1.0)]
    labels = ["誤差なし"] + ["%s %g %s" % (NAMES[k][0], s, NAMES[k][1]) for k, s in chosen[1:]]
    fig, axes = plt.subplots(1, 4, figsize=(22, 7), sharey=True)
    for ax, (column, title, form, k) in zip(axes, [
            ("pixel_p95", "画素のずれ(95%)[画素]", "%.2f", 1),
            ("map_p95", "世界座標のずれ(95%)[m]", "%.2f", 1),
            ("source_median", "点と、画素が見ている場所の\n距離(中央値)[m]", "%.2f", 1),
            ("wrong_material", "物質が違う割合 [%]", "%.1f", 100)]):
        table = np.array([[data.loc[(data["kind"] == kind) & (data["size"] == s) & (data["group"] == g),
                                    column].mean() * k for g in groups] for kind, s in chosen])
        ax.imshow(table, cmap="Blues", vmin=0, vmax=np.nanmax(table) * 1.05, aspect="auto")
        for (i, j), v in np.ndenumerate(table):
            ax.text(j, i, form % v, ha="center", va="center", fontsize=11,
                    color="white" if v > 0.6 * np.nanmax(table) else INK)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g.replace("-", "〜").replace("m", " m") for g in groups])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("HSI カメラからの距離")
    fig.suptitle("距離ごとの影響(3 地点と全部の種の平均)", fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def example(config, out, path, reach=17.0):
    """HSI–LiDAR 間の方位のずれを加えたときの、色を付けた点群。左端は正解。"""
    sizes = [0.2, 0.5, 1.0]
    stations = list(config["stations"])
    fig = plt.figure(figsize=(24, 5.6 * len(stations) + 0.6))
    for i, name in enumerate(stations):
        hsi, geometry, lidar, truth = [dict(np.load(os.path.join(out, name, f + ".npz")))
                                       for f in ("hsi", "geometry", "lidar", "truth")]
        camera = geometry["t_world_hsi"]
        results = [("正解", truth["lidar_xyz"], truth["lidar_pixels"])]
        for s in sizes:
            given, noisy = apply_errors(geometry, lidar, {"mount_azimuth_deg": s}, 0, None)
            r = register(hsi, given, noisy, config["registration"])
            results.append(("方位のずれ %g°(%g 画素)" % (s, s / 0.2), r["points"], r["point_pixels"]))
        for j, (title, points, pixels) in enumerate(results):
            seen = (pixels[:, 0] >= 0) & (np.linalg.norm(points[:, :2] - camera[:2], axis=1) < reach)
            low, high = points[seen].min(axis=0), points[seen].max(axis=0)
            ax = fig.add_subplot(len(stations), 4, 4 * i + j + 1, projection="3d")
            color = _rgb(hsi["cube"][pixels[seen, 0], pixels[seen, 1]], hsi["wavelengths"], 0.35)
            ax.scatter(*points[seen].T, s=2.5, c=color, lw=0, depthshade=False)
            ax.set_box_aspect(high - low, zoom=1.3)
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
            ax.view_init(elev=32, azim=90 - config["stations"][name]["azimuth_deg"] + 180)
            ax.set_axis_off()
            ax.set_title("地点 %s  %s" % (name, title), fontsize=14, y=0.95)
    fig.suptitle("HSI と LiDAR の間の方位がずれると、物体の色が地面にはみ出す(手前 %g m)" % reach, fontsize=17)
    fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0, wspace=0, hspace=0.02)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs/default.yaml")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out = os.path.join(config["output_root"], config["name"])
    data = pd.read_csv(os.path.join(out, "stage4", "errors.csv"))
    tol = config["tolerance"]

    table = tolerance_table(data, tol)
    table.to_csv(os.path.join(out, "stage4", "tolerance.csv"), index=False)
    print(table.to_string(index=False))

    def figure(name):
        return os.path.join(out, "figures", name)
    panels(data, PIXEL_KINDS, [("all", "pixel_p95", "95% の点がこの値以内", BLUE),
                               ("all", "pixel_median", "中央値", ORANGE)],
           "画素のずれ [画素]", "誤差の大きさと画素のずれ(台座ごとの誤差では 0 のまま。6 画素を超える部分は省略)",
           figure("5_pixel_error.png"), (tol["pixel_p95"], "基準: %g 画素" % tol["pixel_p95"]), top=6)
    base = 100 * curve(data, "none", "edge", "wrong_material")["mean"].iloc[0]
    panels(data, PIXEL_KINDS, [("edge", "wrong_material", "物体の縁の近く", BLUE),
                               ("not_edge", "wrong_material", "それ以外", ORANGE)],
           "物質が違う割合 [%]", "誤差の大きさと、物質を取り違える割合", figure("5a_wrong_material.png"),
           (base + 100 * tol["edge_material_increase"], "縁の基準: 誤差なし + %g ポイント"
            % (100 * tol["edge_material_increase"])), percent=True)
    panels(data, ["platform_azimuth_deg", "platform_elevation_deg", "platform_position_m"],
           [("40-60m", "map_p95", "距離 40〜60 m の点", BLUE), ("5-10m", "map_p95", "距離 5〜10 m の点", ORANGE)],
           "世界座標のずれ(95%)[m]", "台座ごとの誤差と、点の世界座標のずれ", figure("5b_map_error.png"),
           (tol["map_p95_m"], "基準: %g m" % tol["map_p95_m"]))
    distance_table(data, config, figure("5c_by_distance.png"))
    example(config, out, figure("5d_example_3d.png"))


if __name__ == "__main__":
    main()
