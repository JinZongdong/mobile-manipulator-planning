"""视觉感知：颜色检测 + 像素反投影到地面平面（针孔相机模型）。"""
import cv2
import numpy as np

from config import BLOCK_TOP, COLORS, GROUND, MIN_BLOB_AREA


class Perception:
    """把相机 RGB 帧转成地面上的世界坐标。"""

    def __init__(self, env):
        self.env = env
        self.fixed_zone_xy = None

    def _focal(self) -> float:
        return self.env.f_px

    # ---------- 颜色检测 ----------
    def _color_mask(self, rgb: np.ndarray, color: str) -> np.ndarray:
        """生成指定颜色的去噪二值掩码。"""
        if color not in COLORS:
            raise ValueError(f"不支持的颜色: {color}")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for lo, hi in COLORS[color]:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))

        # 形态学去噪
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def detect_pixel(self, rgb: np.ndarray, color: str):
        """检测最大颜色区域，返回 (u, v, area) 或 None。

        方块采用完整轮廓质心；相机内参直接由渲染几何确定。
        """
        mask = self._color_mask(rgb, color)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_area = None, 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if area > best_area:
                best, best_area = c, area
        if best is None or best_area < MIN_BLOB_AREA:
            return None

        M = cv2.moments(best)
        u = M["m10"] / max(M["m00"], 1e-6)
        v = M["m01"] / max(M["m00"], 1e-6)
        return u, v, best_area

    # ---------- 像素 → 世界 ----------
    def pixel_to_plane(self, u: float, v: float, plane_z: float = GROUND):
        """把图像像素反投影到 z=plane_z 水平面，返回世界 (x, y)。

        使用渲染器视场角推导的内参，相机位姿从渲染器回读。
        """
        cam_pos, R, _ = self.env.cam_pose()
        f = self._focal()
        cx, cy = self.env.cx, self.env.cy

        # 相机局部坐标：x 右、y 上、z 前（相机朝 -z 看）
        d_cam = np.array([u - cx, -(v - cy), -f])
        d_world = R.T @ d_cam               # 旋转到世界系
        d_world /= np.linalg.norm(d_world)

        t = (plane_z - cam_pos[2]) / d_world[2]
        p = cam_pos + t * d_world
        return float(p[0]), float(p[1])

    # ---------- 一站式：检测并定位 ----------
    def locate(self, rgb: np.ndarray, color: str, plane_z: float = BLOCK_TOP):
        """返回 (x, y, area) 或 None。方块用完整颜色区域质心定位。"""
        det = self.detect_pixel(rgb, color)
        if det is None:
            return None
        u, v, area = det
        x, y = self.pixel_to_plane(u, v, plane_z)
        return x, y, area

    def locate_zone(self, rgb: np.ndarray, color: str, plane_z: float):
        """把圆形标记边界反投影到世界平面，再拟合圆心。

        直接使用图像椭圆质心会受到透视投影影响；先反投影再拟合，更接近
        实际工位中通过平面标记估计目标位姿的做法。
        """
        mask = self._color_mask(rgb, color)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < MIN_BLOB_AREA or len(contour) < 5:
            return None

        points = np.array([
            self.pixel_to_plane(float(u), float(v), plane_z)
            for u, v in contour[:, 0, :]
        ])
        # x²+y² = 2*cx*x + 2*cy*y + k 的线性最小二乘圆拟合
        A = np.column_stack((2.0 * points[:, 0], 2.0 * points[:, 1],
                             np.ones(len(points))))
        b = np.sum(points * points, axis=1)
        solution, *_ = np.linalg.lstsq(A, b, rcond=None)
        center = np.asarray(solution[:2], dtype=float)
        return float(center[0]), float(center[1]), area
