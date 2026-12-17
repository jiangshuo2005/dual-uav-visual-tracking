"""领航无人机 A 的预设轨迹生成器."""

import math
import numpy as np


def get_leader_target(t: float, mode: str = "line") -> tuple[np.ndarray, float]:
    """返回领航无人机 A 在 t 时刻的 (目标位置 [x, y, z], 目标偏航角 target_yaw)。
        所有轨迹均在 t = 0 时从 [0.8, 0.0, 1.0] 平滑起步。
    """
    if mode == "hover":
        return np.array([0.8, 0.0, 1.0], dtype=float), 0.0

    if mode == "line":
        # 在无人机 B 前方进行平滑的横向 + 深度往复运动
        w = 0.8
        x = 1.0 - 0.2 * math.cos(w * t)
        y = 0.6 * math.sin(w * t)
        z = 1.0
        yaw = 0.0
        return np.array([x, y, z], dtype=float), yaw

    if mode == "circle":
        # 以 [0.0, 0.0, 1.0] 为圆心、半径 0.8 米的水平圆周轨迹
        w = 0.6
        r = 0.8
        x = r * math.cos(w * t)
        y = r * math.sin(w * t)
        z = 1.0
        vx = -r * w * math.sin(w * t)
        vy = r * w * math.cos(w * t)
        yaw = math.atan2(vy, vx)#调整偏航角，会转向
        return np.array([x, y, z], dtype=float), yaw

    if mode == "figure8":
        # 位于无人机 B 前方的三维“8”字形轨迹
        w = 0.6
        x = 1.0 - 0.2 * math.cos(2.0 * w * t)
        y = 0.6 * math.sin(w * t)
        z = 1.0 + 0.2 * math.sin(w * t)
        yaw = 0.0
        return np.array([x, y, z], dtype=float), yaw

    raise ValueError(f"Unknown trajectory mode: {mode!r}. Expected hover, line, circle, or figure8.")
