"""段階 1 の確認用の図。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "Noto Sans CJK JP"
INK = "#0b0b0b"
STATION, HEADING, OBJECT = "#ffe000", "#ff30ff", "#00e5ff"


def _rgb(cube, wavelengths, scale):
    bands = [int(np.argmin(np.abs(wavelengths - w))) for w in (640, 550, 460)]
    rgb = np.clip(cube[..., bands] / scale, 0, 1) ** (1 / 1.8)
    return np.where(np.isnan(rgb), 0.85, rgb)


def _direction(azimuth_deg):
    a = np.deg2rad(azimuth_deg)
    return np.array([np.sin(a), np.cos(a)])


def _object_labels(ax, object_id):
    """画像の上で、見えている物体を輪郭と番号で示す。"""
    for i in np.unique(object_id[object_id > 0]):
        mask = object_id == i
        ax.contour(mask, levels=[0.5], colors=OBJECT, linewidths=0.8)
        rows, cols = np.nonzero(mask)
        ax.annotate(str(i), (cols.mean(), rows.min()), xytext=(0, 3), ha="center",
                    textcoords="offset points", color="white", fontsize=10, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.7))


def plan_view(world, config, results, path):
    g = world.ground
    image = _rgb(g.spectra, world.wavelengths, 0.35)
    extent = [-0.5, g.n_cols - 0.5, -0.5, g.n_rows - 0.5]
    fig = plt.figure(figsize=(15, 11))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.75, 1])
    main = fig.add_subplot(grid[:, 0])
    axes = [main] + [fig.add_subplot(grid[i, 1]) for i in range(len(results))]
    half = config["hsi"]["swing_half_range_deg"]
    for ax in axes:
        ax.imshow(image, extent=extent, interpolation="nearest")
        for name, (geometry, _, _) in results.items():
            p = geometry["t_world_hsi"][:2]
            az = config["stations"][name]["azimuth_deg"]
            wedge = np.array([p + r * _direction(az + b)
                              for r, b in [(30, -half), (0, 0), (30, half)]])
            ax.plot(wedge[:, 0], wedge[:, 1], color="white", lw=1.4)
            tip = p + (16 if ax is main else 4) * _direction(az)
            ax.annotate("", tip, p, arrowprops=dict(arrowstyle="-|>", color=HEADING, lw=2.5))
            ax.plot(*p, "s", color=STATION, ms=9, mec="black")
        for obj in world.objects:
            ax.fill(*obj.outline().T, fc="none", ec=OBJECT, lw=1.5)
    for name, (geometry, _, _) in results.items():
        p = geometry["t_world_hsi"][:2]
        main.annotate(name, p, xytext=(-14, -16), textcoords="offset points", color="white",
                      fontsize=15, weight="bold",
                      bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.7))
    main.set(xlim=extent[:2], ylim=extent[2:], xlabel="x = 東 [m]", ylabel="y = 北 [m]",
             title="① campus 1 と撮影地点(黄 = 地点、マゼンタ = 向き、白 = 視野 ±%g°・30 m まで)" % half)
    for ax, (name, (geometry, _, truth)) in zip(axes[1:], results.items()):
        center = geometry["t_world_hsi"][:2] + 8 * _direction(config["stations"][name]["azimuth_deg"])
        xyz = truth["hsi_xyz"][truth["hsi_object_id"] == 0]
        ax.plot(xyz[:, 0], xyz[:, 1], ",", color="white", alpha=0.6)
        for i, obj in enumerate(world.objects, start=1):
            if np.abs(obj.center[:2] - center).max() < 10:
                ax.annotate(str(i), obj.center[:2], xytext=(9, 7), textcoords="offset points",
                            color="white", weight="bold",
                            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.7))
        ax.set(xlim=center[0] + np.array([-10, 10]), ylim=center[1] + np.array([-10, 10]),
               title="%s の拡大(白い点 = HSI が見た地面、水色 = 物体)" % name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _panels(config, results, draw, title, path):
    fig, axes = plt.subplots(len(results), 1, figsize=(9.5, 18), constrained_layout=True)
    for ax, (name, (_, hsi, truth)) in zip(np.atleast_1d(axes), results.items()):
        draw(fig, ax, hsi, truth)
        _object_labels(ax, truth["hsi_object_id"])
        ax.set(xlabel="ライン(左 → 右)", ylabel="画素(上 → 下)",
               title="地点 %s(方位角 %g°)" % (name, config["stations"][name]["azimuth_deg"]))
    fig.suptitle(title, color=INK)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pseudo_rgb(config, results, path):
    def draw(fig, ax, hsi, truth):
        ax.imshow(_rgb(hsi["cube"], hsi["wavelengths"], 0.35), interpolation="nearest")
    _panels(config, results, draw,
            "② 擬似 RGB(640 / 550 / 460 nm、灰色 = 無効、水色の線と番号 = 追加した物体)", path)


def distance(config, results, path):
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#d9d9d9")

    def draw(fig, ax, hsi, truth):
        d = truth["hsi_distance"]
        im = ax.imshow(np.ma.masked_invalid(d), norm=LogNorm(2, 200), cmap=cmap,
                       interpolation="nearest")
        bar = fig.colorbar(im, ax=ax, ticks=[2, 5, 10, 20, 50, 100, 200], shrink=0.8)
        bar.ax.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
        bar.ax.minorticks_off()
        bar.set_label("距離 [m](対数)")
    _panels(config, results, draw, "③ HSI カメラからの距離(灰色 = 無効、水色の線と番号 = 追加した物体)", path)


HIDDEN = "#ff30ff"
JUDGEMENTS = [("o", "#2a78d6", "HSI カメラから見て隠れている点を、正しく識別した"),
              ("^", "#e34948", "HSI カメラから見て隠れている点を、隠れていないと誤認した"),
              ("x", "#eda100", "HSI カメラから見て見えている点を、隠れていると誤認した")]


def _judgement_masks(truth, registered):
    """JUDGEMENTS と同じ順。"""
    from .registration import OCCLUDED
    said, hidden = registered["point_status"] == OCCLUDED, truth["lidar_occluded"]
    visible = truth["lidar_pixels"][:, 0] >= 0
    return [said & hidden, ~said & hidden, said & visible]


def _legend_below(fig, entries):
    """図の一番下にまとめた凡例。entries は (印, 色, 説明)。"""
    handles = [Line2D([], [], ls="", marker=m, color=c, mec="black" if m == "s" else c, ms=10, label=t)
               for m, c, t in entries]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=13, frameon=True)


def _top_view(ax, config, name, geometry):
    p = geometry["t_world_hsi"][:2]
    ax.plot(*p, "s", color=STATION, ms=9, mec="black")
    c = p + 9 * _direction(config["stations"][name]["azimuth_deg"])
    ax.set(xlim=(c[0] - 10, c[0] + 10), ylim=(c[1] - 10, c[1] + 10), aspect="equal",
           xlabel="x = 東 [m]", ylabel="y = 北 [m]")


def _colored_points(ax, hsi, points, pixels, hidden):
    """写っている点を対応する HSI 画素の色で、隠れた点をマゼンタで描く。"""
    seen = pixels[:, 0] >= 0
    color = _rgb(hsi["cube"][pixels[seen, 0], pixels[seen, 1]], hsi["wavelengths"], 0.35)
    ax.scatter(points[seen, 0], points[seen, 1], s=2, c=color, lw=0)
    ax.scatter(points[hidden, 0], points[hidden, 1], s=4, color=HIDDEN, lw=0)


def occlusion(config, results, path):
    """左: 隠れた点の判定の正誤を反射率の画像に重ねる。右: 色を付けた点群を真上から見る。"""
    from .registration import OCCLUDED, find_pixels
    cmap = LinearSegmentedColormap.from_list("reflectance", ["#303030", "#ffffff"])
    cmap.set_bad("#dcebf5")
    fig, axes = plt.subplots(len(results), 2, figsize=(18, 19.5),
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    for (left, right), (name, (geometry, hsi, truth, reg)) in zip(axes, results.items()):
        bands = [int(np.argmin(np.abs(hsi["wavelengths"] - w))) for w in (640, 550, 460)]
        reflectance = np.ma.masked_invalid(hsi["cube"][..., bands].mean(axis=2))
        im = left.imshow(reflectance, cmap=cmap, vmin=0, vmax=0.4, interpolation="nearest")
        fig.colorbar(im, ax=left, extend="both", shrink=0.8).set_label(
            "反射率(640 / 550 / 460 nm の平均)")
        nominal, _, _ = find_pixels(reg["points"], geometry)
        masks = _judgement_masks(truth, reg)
        for (marker, color, _), mask in zip(JUDGEMENTS, masks):
            left.scatter(nominal[mask, 1], nominal[mask, 0], s=16, marker=marker, color=color, lw=1.0)
        left.set(xlabel="ライン(左 → 右)", ylabel="画素(上 → 下)",
                 title="地点 %s: 隠れた点の判定(青 %d 点、赤 %d 点、黄 %d 点)"
                 % ((name,) + tuple(m.sum() for m in masks)))
        _colored_points(right, hsi, reg["points"], reg["point_pixels"], reg["point_status"] == OCCLUDED)
        _top_view(right, config, name, geometry)
        right.set_title("地点 %s: HSI の色を付けた LiDAR 点群(真上から)" % name)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _legend_below(fig, JUDGEMENTS + [
        (".", HIDDEN, "右の図: 隠れていると判定して除いた点"),
        ("s", STATION, "右の図: HSI カメラの位置(左の図の薄い水色は、空など何にも当たらない画素)")])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def truth_vs_registration(config, results, path):
    """HSI が実際に見ている点(正解)と、位置合わせの結果と、その違いを真上から並べる。"""
    from .registration import OCCLUDED
    fig, axes = plt.subplots(len(results), 3, figsize=(19, 22.5))
    for row, (name, (geometry, hsi, truth, reg)) in zip(axes, results.items()):
        points, said = reg["points"], reg["point_status"] == OCCLUDED
        hidden, true_pixels = truth["lidar_occluded"], truth["lidar_pixels"]
        _colored_points(row[0], hsi, points, true_pixels, hidden)
        _colored_points(row[1], hsi, points, reg["point_pixels"], said)
        row[2].scatter(points[:, 0], points[:, 1], s=1, color="#dddddd", lw=0)
        _, missed, wrong = _judgement_masks(truth, reg)
        for (marker, color, _), mask in zip(JUDGEMENTS[1:], [missed, wrong]):
            row[2].scatter(points[mask, 0], points[mask, 1], s=22, marker=marker, color=color, lw=1.2)
        for ax in row:
            _top_view(ax, config, name, geometry)
        row[0].set_title("地点 %s ① 正解: HSI が実際に見ている点\n見える %d 点、隠れ %d 点"
                         % (name, (true_pixels[:, 0] >= 0).sum(), hidden.sum()))
        row[1].set_title("地点 %s ② 位置合わせの結果\n見える %d 点、隠れ %d 点"
                         % (name, (reg["point_pixels"][:, 0] >= 0).sum(), said.sum()))
        row[2].set_title("地点 %s ③ ①と②の判定が違う点\n赤 %d 点、黄 %d 点"
                         % (name, missed.sum(), wrong.sum()))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.965, bottom=0.13, hspace=0.24, wspace=0.14)
    _legend_below(fig, [
        (".", "#8a7f66", "①②: 見えている点(色は対応する HSI の画素の色)"),
        (".", HIDDEN, "①②: HSI カメラから見て隠れている点"),
        ("^", JUDGEMENTS[1][1], "③: " + JUDGEMENTS[1][2]),
        ("x", JUDGEMENTS[2][1], "③: " + JUDGEMENTS[2][2] + "(灰色は LiDAR の全点)"),
        ("s", STATION, "HSI カメラの位置(点数は地点の全体。図は手前の 20 m 四方だけ)")])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def truth_vs_registration_3d(config, results, path, marks=True, reach=17.0):
    """左: 正解、右: 位置合わせの結果。カメラの斜め後ろの上から見た 3 次元の点群。

    marks=False なら、見えている点だけを HSI の色で描き、隠れた点・誤認・カメラの印を付けない。
    """
    from .registration import OCCLUDED
    fig = plt.figure(figsize=(20, 25))
    for i, (name, (geometry, hsi, truth, reg)) in enumerate(results.items()):
        camera = geometry["t_world_hsi"]
        azimuth = config["stations"][name]["azimuth_deg"]
        points = reg["points"]
        near = np.linalg.norm(points[:, :2] - camera[:2], axis=1) < reach
        _, missed, wrong = _judgement_masks(truth, reg)
        low = points[near].min(axis=0)
        high = np.maximum(points[near].max(axis=0), camera)
        low = np.minimum(low, camera)
        panels = [("正解: HSI が実際に見ている点", truth["lidar_pixels"], truth["lidar_occluded"], False),
                  ("シミュレーション: 位置合わせの結果", reg["point_pixels"],
                   reg["point_status"] == OCCLUDED, True)]
        for j, (title, pixels, hidden, show_errors) in enumerate(panels):
            ax = fig.add_subplot(len(results), 2, 2 * i + j + 1, projection="3d",
                                 computed_zorder=False)
            seen = near & (pixels[:, 0] >= 0)
            color = _rgb(hsi["cube"][pixels[seen, 0], pixels[seen, 1]], hsi["wavelengths"], 0.35)
            ax.scatter(*points[seen].T, s=2.5, c=color, lw=0, depthshade=False, zorder=1)
            if marks:
                ax.scatter(*points[near & hidden].T, s=7, color=HIDDEN, lw=0, depthshade=False,
                           zorder=2)
                ax.scatter(*camera, s=90, marker="s", color=STATION, edgecolor="black",
                           depthshade=False, zorder=4)
            if marks and show_errors:
                for (marker, c, _), mask in zip(JUDGEMENTS[1:], [missed, wrong]):
                    ax.scatter(*points[near & mask].T, s=22, marker=marker, color=c,
                               depthshade=False, zorder=3)
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
                   xlabel="x = 東 [m]", ylabel="y = 北 [m]")
            ax.set_zlabel("z = 標高 [m]", labelpad=0)
            ax.locator_params(axis="z", nbins=3)
            ax.set_box_aspect(high - low, zoom=1.25)  # 縦横高さを同じ縮尺にする
            # 物体の左の裏側にできる影が見えるよう、真後ろから左へ 35° 回り込む
            ax.view_init(elev=32, azim=90 - azimuth + 180 - 35)
            count = "見える %d 点" % seen.sum()
            if marks:
                count += "、隠れ %d 点" % (near & hidden).sum()
            ax.set_title("地点 %s %s\n図の範囲: %s" % (name, title, count), fontsize=14, y=0.98)
    fig.subplots_adjust(left=0.01, right=0.98, top=0.97, bottom=0.1, hspace=0.06, wspace=0.02)
    entries = [(".", "#8a7f66", "見えている点(色は対応する HSI の画素の色)")]
    if not marks:
        fig.text(0.5, 0.06, "点の色 = 対応する HSI の画素の色(640 / 550 / 460 nm)。"
                 "隠れている点は描いていない。\n点群はカメラから水平に %g m 以内だけ" % reach,
                 ha="center", fontsize=14)
        fig.savefig(path, dpi=100)
        plt.close(fig)
        return
    _legend_below(fig, entries + [
        (".", HIDDEN, "HSI カメラから見て隠れている点(左は正解、右は判定)"),
        ("^", JUDGEMENTS[1][1], "右だけ: " + JUDGEMENTS[1][2]),
        ("x", JUDGEMENTS[2][1], "右だけ: " + JUDGEMENTS[2][2]),
        ("s", STATION, "HSI カメラの位置(点群はカメラから水平に %g m 以内だけ)" % reach)])
    fig.savefig(path, dpi=100)
    plt.close(fig)


def reflectance_3d(config, results, path):
    """左: 正解、右: 位置合わせの結果。反射率の濃淡で、カメラの真後ろの少し上から全体を見る。"""
    cmap = LinearSegmentedColormap.from_list("reflectance", ["#303030", "#ffffff"])
    fig = plt.figure(figsize=(21, 24))
    for i, (name, (geometry, hsi, truth, reg)) in enumerate(results.items()):
        points, camera = reg["points"], geometry["t_world_hsi"]
        bands = [int(np.argmin(np.abs(hsi["wavelengths"] - w))) for w in (640, 550, 460)]
        reflectance = hsi["cube"][..., bands].mean(axis=2)
        shown = (truth["lidar_pixels"][:, 0] >= 0) | (reg["point_pixels"][:, 0] >= 0)
        low = np.minimum(points[shown].min(axis=0), camera)
        high = np.maximum(points[shown].max(axis=0), camera)
        for j, (title, pixels) in enumerate([
                ("正解: HSI が実際に見ている点", truth["lidar_pixels"]),
                ("シミュレーション: 位置合わせの結果", reg["point_pixels"])]):
            ax = fig.add_subplot(len(results), 2, 2 * i + j + 1, projection="3d")
            seen = pixels[:, 0] >= 0
            value = reflectance[pixels[seen, 0], pixels[seen, 1]]
            im = ax.scatter(*points[seen].T, s=2.5, c=value, cmap=cmap, vmin=0, vmax=0.4, lw=0,
                            depthshade=False)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((0.863, 0.922, 0.961, 1.0))  # 白い点が見えるよう薄い水色
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
                   xlabel="x = 東 [m]", ylabel="y = 北 [m]")
            ax.set_zlabel("z = 標高 [m]")
            ax.locator_params(axis="z", nbins=4)
            ax.set_box_aspect(high - low, zoom=1.3)
            ax.view_init(elev=22, azim=90 - config["stations"][name]["azimuth_deg"] + 180)
            ax.set_title("地点 %s %s\n見える %d 点" % (name, title, seen.sum()), fontsize=14, y=0.97)
    fig.subplots_adjust(left=0.01, right=0.97, top=0.97, bottom=0.09, hspace=0.05, wspace=0.03)
    bar = fig.colorbar(im, cax=fig.add_axes([0.3, 0.06, 0.4, 0.012]), orientation="horizontal",
                       extend="both")
    bar.set_label("反射率(640 / 550 / 460 nm の平均)", fontsize=14)
    fig.text(0.5, 0.015, "点の濃淡 = 対応する HSI の画素の反射率。隠れている点は描いていない。"
             "範囲は LiDAR の届く 60 m まで", ha="center", fontsize=14)
    fig.savefig(path, dpi=100)
    plt.close(fig)
