"""Step 4: Image-Based Visual Servoing (IBVS) tracker for Follower Drone B."""

import math
import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class VisualFollowerController:
    """Computes Drone B's target [x, y, z, yaw] from a normalized 2D bounding box (xc, yc, w, h, conf)."""

    def __init__(
        self,
        init_pos: np.ndarray,
        init_yaw: float = 0.0,
        target_w: float = 0.16,
        kp_yaw: float = 2.2,
        kp_dist: float = 4.0,
        kp_z: float = 1.6,
        max_fwd_speed: float = 0.9,
        max_z_speed: float = 0.6,
        max_yaw_rate: float = 1.5,
        min_z: float = 0.35,
        max_z: float = 2.5,
    ) -> None:
        self.target_pos = np.array(init_pos, dtype=float).copy()
        self.target_yaw = float(init_yaw)
        self.target_w = target_w

        self.kp_yaw = kp_yaw
        self.kp_dist = kp_dist
        self.kp_z = kp_z

        self.max_fwd_speed = max_fwd_speed
        self.max_z_speed = max_z_speed
        self.max_yaw_rate = max_yaw_rate
        self.min_z = min_z
        self.max_z = max_z

        self.lost_steps = 0
        self.last_err_x = 0.0

    def update(
        self,
        state_b: np.ndarray,
        bbox: tuple[float, float, float, float, float] | None,#(xc, yc, w, h, conf)
        dt: float,#就是微分函数中的dt
    ) -> tuple[np.ndarray, float]:
        """Update and return (target_pos, target_yaw) for Drone B's PID controller."""
        pos_b = state_b[0:3]

        if bbox is not None:
            xc, yc, w, _h, _conf = bbox
            self.lost_steps = 0
            #err_x/y是用来判断A机在画面的上下左右那一面，同时，如果无人机飞丢了，记住最后一帧出现的方位，掉头去找
            err_x = 0.5 - xc
            err_y = 0.5 - yc
            err_dist = self.target_w - w#距离偏差，靠着检测框的大小预测距离
            self.last_err_x = err_x
#下面是PID部分
            #比例部分
            yaw_rate = float(np.clip(self.kp_yaw * err_x, -self.max_yaw_rate, self.max_yaw_rate))
            v_fwd = float(np.clip(self.kp_dist * err_dist, -self.max_fwd_speed, self.max_fwd_speed))
            vz = float(np.clip(self.kp_z * err_y, -self.max_z_speed, self.max_z_speed))

            self.target_yaw = wrap_angle(self.target_yaw + yaw_rate * dt)
            heading = np.array([math.cos(self.target_yaw), math.sin(self.target_yaw), 0.0])
            self.target_pos += heading * (v_fwd * dt)
            self.target_pos[2] = float(np.clip(self.target_pos[2] + vz * dt, self.min_z, self.max_z))

            # Anti-windup: keep setpoint within 0.35m of actual drone position
            delta = self.target_pos - pos_b
            norm = float(np.linalg.norm(delta))
            if norm > 0.35:
                self.target_pos = pos_b + delta * (0.35 / norm)
        else:
            self.lost_steps += 1
            # Hold position and slowly yaw toward last seen side to re-acquire target
            self.target_pos = pos_b.copy()
            self.target_pos[2] = float(np.clip(self.target_pos[2], self.min_z, self.max_z))
            if self.lost_steps > 5:
                search_dir = 1.0 if self.last_err_x >= 0.0 else -1.0
                self.target_yaw = wrap_angle(self.target_yaw + search_dir * 0.8 * dt)

        return self.target_pos.copy(), self.target_yaw
