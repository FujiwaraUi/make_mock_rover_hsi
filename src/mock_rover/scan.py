"""走査方式。ラインごとの視線の始点と向きを HSI カメラ座標系で返す。

カメラ座標系は x = 前(中心の方位角)、y = 左、z = 上。原点は首振りの中心で、水平に置く。
後の処理は走査方式を知らない。ミラー走査を加えるときは、同じ 2 つのメソッドを持つ型を足す。
"""
import numpy as np


class SwingScan:
    """鉛直軸まわりの首振り。行は上から下、ライン(列)は左から右。"""

    def __init__(self, swing_half_range_deg, n_lines, n_pixels, fov_deg,
                 center_elevation_deg):
        self.n_lines = n_lines
        self.n_pixels = n_pixels
        self.line_step = 2.0 * swing_half_range_deg / n_lines
        self.pixel_step = float(fov_deg) / n_pixels
        self.left = -float(swing_half_range_deg)              # 右回りを正とする方位の左端
        self.top = center_elevation_deg + fov_deg / 2.0       # 仰角の上端

    def rays(self):
        """始点 (ライン, 3) と、長さ 1 の向き (画素, ライン, 3)。"""
        bearing = np.deg2rad(self.left + (np.arange(self.n_lines) + 0.5) * self.line_step)
        elevation = np.deg2rad(self.top - (np.arange(self.n_pixels) + 0.5) * self.pixel_step)
        el, be = np.meshgrid(elevation, bearing, indexing="ij")
        return np.zeros((self.n_lines, 3)), directions_from_angles(be, el)

    def pixel_of(self, points):
        """カメラ座標の点 (N, 3) を見る画素の行と列 (N, 2)。視野の外は -1。正解を作るためのもの。"""
        bearing = np.rad2deg(np.arctan2(-points[:, 1], points[:, 0]))
        elevation = np.rad2deg(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
        line = np.floor((bearing - self.left) / self.line_step).astype(int)
        pixel = np.floor((self.top - elevation) / self.pixel_step).astype(int)
        inside = ((line >= 0) & (line < self.n_lines) & (pixel >= 0) & (pixel < self.n_pixels))
        return np.where(inside[:, None], np.stack([pixel, line], axis=1), -1)


def directions_from_angles(bearing, elevation):
    """右回りの方位と仰角 [rad] から、x = 前、y = 左、z = 上 の単位ベクトル。"""
    return np.stack([np.cos(elevation) * np.cos(bearing),
                     -np.cos(elevation) * np.sin(bearing),
                     np.sin(elevation)], axis=-1)
