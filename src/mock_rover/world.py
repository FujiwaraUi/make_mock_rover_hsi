"""世界: 地面と追加の物体。外に見せる窓口は World.cast(視線 → 位置・物質・スペクトル)だけ。

座標は x = 東、y = 北、z = 上 [m]。画素 (行, 列) の中心は x = 列、y = (行数 - 1) - 行。
"""
from collections import namedtuple

import numpy as np
import scipy.io
from scipy.interpolate import griddata

MATERIAL_NONE = 0        # 何にも当たらない
MATERIAL_UNLABELED = -1  # campus 1 でラベルなし
MATERIAL_NAMES = {
    -1: "ラベルなし", 1: "trees", 2: "grass_pure", 3: "grass_groundsurface",
    4: "dirt_and_sand", 5: "road_materials", 6: "water", 7: "shadow_building",
    8: "buildings", 9: "sidewalk", 10: "yellowcurb", 11: "cloth_panels",
}
OBJECT_NONE = -1         # 何にも当たらない
OBJECT_GROUND = 0        # 地面。追加の物体は 1 から

# distance: 視線に沿った距離(当たらなければ inf)。position, spectrum は当たらなければ NaN
Hit = namedtuple("Hit", "distance position material object_id spectrum")


class Ground:
    """画素の中心の間を双一次補間した面。画素の中心で囲まれた範囲の外には何もない。"""

    def __init__(self, z, labels, spectra):
        self.z = np.asarray(z, dtype=float)
        self.labels = np.asarray(labels)
        self.spectra = spectra
        self.n_rows, self.n_cols = self.z.shape
        self.z_by_y = self.z[::-1]  # [y, x] で引けるように南北を反転

    def height(self, x, y):
        ix = np.clip(np.floor(x).astype(int), 0, self.n_cols - 2)
        iy = np.clip(np.floor(y).astype(int), 0, self.n_rows - 2)
        u, v = x - ix, y - iy
        g = self.z_by_y
        return ((1 - u) * (1 - v) * g[iy, ix] + u * (1 - v) * g[iy, ix + 1]
                + (1 - u) * v * g[iy + 1, ix] + u * v * g[iy + 1, ix + 1])

    def pixel(self, x, y):
        """最も近い画素の行と列。"""
        col = np.clip(np.rint(x).astype(int), 0, self.n_cols - 1)
        row = np.clip(self.n_rows - 1 - np.rint(y).astype(int), 0, self.n_rows - 1)
        return row, col

    def intersect(self, origins, directions, max_distance):
        """視線を格子のマスごとに進め、各マスの双一次面との交点を 2 次方程式で解く。

        始点は地面の範囲内にあること。
        """
        n = len(origins)
        result = np.full(n, np.inf)
        o, d = origins, directions
        inside = ((o[:, 0] >= 0) & (o[:, 0] <= self.n_cols - 1)
                  & (o[:, 1] >= 0) & (o[:, 1] <= self.n_rows - 1))
        if not inside.all():
            raise ValueError("視線の始点が地面の範囲の外にある")

        z_max = self.z.max()
        step = np.where(d[:, :2] >= 0, 1, -1)
        cell = np.floor(o[:, :2]).astype(int)
        # マスの境界から負の向きへ出る視線は、手前のマスから始まる
        cell -= ((cell == o[:, :2]) & (d[:, :2] < 0)).astype(int)
        # 範囲の端に沿う視線
        cell = np.clip(cell, 0, [self.n_cols - 2, self.n_rows - 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            t_delta = np.where(d[:, :2] != 0, 1 / np.abs(d[:, :2]), np.inf)
            t_next = np.where(d[:, :2] != 0,
                              (cell + (step > 0) - o[:, :2]) / d[:, :2], np.inf)
        t0 = np.zeros(n)
        active = np.arange(n)
        limit = np.broadcast_to(max_distance, (n,))

        while len(active):
            a = active
            t1 = np.minimum(t_next[a].min(axis=1), limit[a])
            s = self._solve_cell(o[a], d[a], cell[a], t0[a], t1)
            hit = np.isfinite(s)
            result[a[hit]] = s[hit]

            axis = np.argmin(t_next[a], axis=1)
            cell[a, axis] += step[a, axis]
            t0[a] = t1
            t_next[a, axis] += t_delta[a, axis]
            z_now = o[a, 2] + t1 * d[a, 2]
            alive = (~hit & (t1 < limit[a])
                     & (cell[a, 0] >= 0) & (cell[a, 0] <= self.n_cols - 2)
                     & (cell[a, 1] >= 0) & (cell[a, 1] <= self.n_rows - 2)
                     & ~((z_now > z_max) & (d[a, 2] >= 0)))
            active = a[alive]
        return result

    def _solve_cell(self, o, d, cell, t0, t1):
        """区間 [t0, t1] で、視線の高さと面の高さが初めて一致する t。なければ inf。"""
        g = self.z_by_y
        ix, iy = cell[:, 0], cell[:, 1]
        z00, z10 = g[iy, ix], g[iy, ix + 1]
        z01, z11 = g[iy + 1, ix], g[iy + 1, ix + 1]
        b, c, e = z10 - z00, z01 - z00, z00 - z10 - z01 + z11
        # 桁落ちを避けるため、区間の始まりから測った s で解く
        p = o + t0[:, None] * d
        u, v = p[:, 0] - ix, p[:, 1] - iy
        du, dv, dz = d[:, 0], d[:, 1], d[:, 2]
        # 高さの差 f(s) = qa s^2 + qb s + qc
        qa = -e * du * dv
        qb = dz - b * du - c * dv - e * (u * dv + v * du)
        qc = p[:, 2] - (z00 + b * u + c * v + e * u * v)
        length = np.where(np.isfinite(t1), t1 - t0, np.inf)

        disc = qb * qb - 4 * qa * qc
        root = np.sqrt(np.maximum(disc, 0))
        q = -0.5 * (qb + np.where(qb >= 0, root, -root))
        with np.errstate(divide="ignore", invalid="ignore"):
            roots = np.stack([q / qa, qc / q])
        eps = 1e-9
        ok = (disc >= 0) & np.isfinite(roots) & (roots >= -eps) & (roots <= length + eps)
        s = np.where(ok, roots, np.inf).min(axis=0)
        return t0 + np.maximum(s, 0)


class Box:
    """水平に置いた箱。size = (辺 1, 辺 2, 高さ)。辺 1 は方位角 yaw を向く。"""

    def __init__(self, center, size, yaw_deg):
        self.center = np.asarray(center, dtype=float)
        self.half = np.asarray(size, dtype=float) / 2
        yaw = np.deg2rad(yaw_deg)
        self.axes = np.array([[np.sin(yaw), np.cos(yaw), 0],
                              [-np.cos(yaw), np.sin(yaw), 0],
                              [0, 0, 1]])

    def intersect(self, origins, directions):
        o = (origins - self.center) @ self.axes.T
        d = directions @ self.axes.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-self.half - o) / d
            t2 = (self.half - o) / d
        near = np.fmin(t1, t2).max(axis=1)
        far = np.fmax(t1, t2).min(axis=1)
        return np.where((near <= far) & (near > 0), near, np.inf)

    def outline(self):
        """真上から見た輪郭 (K, 2)。"""
        s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * self.half[:2]
        return self.center[:2] + s @ self.axes[:2, :2]


class Sphere:
    def __init__(self, center, radius):
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)

    def intersect(self, origins, directions):
        oc = origins - self.center
        b = np.sum(oc * directions, axis=1)
        disc = b * b - (np.sum(oc * oc, axis=1) - self.radius ** 2)
        t = -b - np.sqrt(np.maximum(disc, 0))
        return np.where((disc >= 0) & (t > 0), t, np.inf)

    def outline(self):
        a = np.linspace(0, 2 * np.pi, 61)
        return self.center[:2] + self.radius * np.stack([np.cos(a), np.sin(a)], axis=1)


class World:
    def __init__(self, ground, wavelengths, objects=(), object_materials=(),
                 object_spectra=()):
        """objects の i 番目の物体番号は i + 1。"""
        self.ground = ground
        self.wavelengths = np.asarray(wavelengths)
        self.objects = list(objects)
        self.object_materials = list(object_materials)
        self.object_spectra = list(object_spectra)

    def cast(self, origins, directions, max_distance=np.inf, with_spectrum=True):
        """視線 (N, 3) が最初に当たる場所を返す。directions は長さ 1 であること。"""
        origins = np.asarray(origins, dtype=float)
        directions = np.asarray(directions, dtype=float)
        distance = self.ground.intersect(origins, directions, max_distance)
        object_id = np.where(np.isfinite(distance), OBJECT_GROUND, OBJECT_NONE)
        for i, obj in enumerate(self.objects, start=1):
            t = obj.intersect(origins, directions)
            closer = (t < distance) & (t <= max_distance)
            distance = np.where(closer, t, distance)
            object_id[closer] = i

        hit = np.isfinite(distance)
        position = np.full(origins.shape, np.nan)
        position[hit] = origins[hit] + distance[hit, None] * directions[hit]

        material = np.full(len(origins), MATERIAL_NONE, dtype=np.int16)
        on_ground = object_id == OBJECT_GROUND
        row, col = self.ground.pixel(position[on_ground, 0], position[on_ground, 1])
        material[on_ground] = self.ground.labels[row, col]
        spectrum = None
        if with_spectrum:
            spectrum = np.full((len(origins), len(self.wavelengths)), np.nan, np.float32)
            spectrum[on_ground] = self.ground.spectra[row, col]
        for i, (m, s) in enumerate(zip(self.object_materials, self.object_spectra), start=1):
            material[object_id == i] = m
            if with_spectrum:
                spectrum[object_id == i] = s
        return Hit(distance, position, material, object_id, spectrum)


def load_campus(path):
    """campus 1 を読み、(Ground, 波長, 補間した画素の mask) を返す。"""
    hsi = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)["hsi"]
    lidar = hsi.Lidar[0].z
    z = lidar[..., 0].astype(float)
    missing = (lidar[..., 0] == 0) & (lidar[..., 1] == 0)
    if missing.any():
        rc = np.argwhere(~missing)
        target = np.argwhere(missing)
        filled = griddata(rc, z[~missing], target, method="linear")
        # 有効な画素に囲まれていない所は、線形補間できないので最も近い値を使う
        nearest = griddata(rc, z[~missing], target, method="nearest")
        z[missing] = np.where(np.isnan(filled), nearest, filled)
    ground = Ground(z, hsi.sceneLabels.labels.astype(np.int16), hsi.Data.astype(np.float32))
    return ground, np.asarray(hsi.info.wavelength, dtype=float), missing


def station_xy(ground, station):
    return float(station["col"]), float(ground.n_rows - 1 - station["row"])


def build_world(config):
    """設定から世界を作る。(World, 補間した画素の mask) を返す。"""
    ground, wavelengths, filled = load_campus(config["input_mat"])
    objects, materials, spectra = [], [], []
    for spec in config["objects"] if config["objects_enabled"] else []:
        station = config["stations"][spec["station"]]
        x0, y0 = station_xy(ground, station)
        az = np.deg2rad(station["azimuth_deg"] + spec["bearing_deg"])
        x = x0 + spec["distance_m"] * np.sin(az)
        y = y0 + spec["distance_m"] * np.cos(az)
        base = float(ground.height(np.array(x), np.array(y)))
        if spec["shape"] == "box":
            # 傾いた地面から浮かないよう、底を少し埋める。地上の高さは size_m のまま
            length, width, height = spec["size_m"]
            bury = 0.2
            objects.append(Box([x, y, base + (height - bury) / 2],
                               [length, width, height + bury], spec["yaw_deg"]))
        elif spec["shape"] == "sphere":
            objects.append(Sphere([x, y, base + spec["radius_m"]], spec["radius_m"]))
        else:
            raise ValueError("未知の形: %s" % spec["shape"])
        materials.append(spec["material"])
        spectra.append(ground.spectra[ground.labels == spec["material"]].mean(axis=0))
    return World(ground, wavelengths, objects, materials, spectra), filled
