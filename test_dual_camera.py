"""Minimal dual-drone hover + Drone B onboard camera verification script."""

import time
import cv2
import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics


def get_onboard_camera_bgr(state_b: np.ndarray, client_id: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Render渲染 an RGB image from Drone B's forward-facing onboard camera."""
    pos = state_b[0:3]
    quat = state_b[3:7]
    rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)#当前机体在世界坐标系中的位置
    #机体坐标系转换为世界坐标系，@是矩阵乘法
    forward = rot @ np.array([1.0, 0.0, 0.0])
    up = rot @ np.array([0.0, 0.0, 1.0])

    # Place camera slightly in front of Drone B to avoid self-occlusion自遮挡
    cam_eye = pos + 0.08 * forward
    cam_target = pos + 2.0 * forward#两点确定一条直线，据此来查看拍摄方向

    view_matrix = p.computeViewMatrix(
        cameraEyePosition=cam_eye.tolist(),
        cameraTargetPosition=cam_target.tolist(),
        cameraUpVector=up.tolist(),
        physicsClientId=client_id,
    )
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=60.0,
        aspect=float(width) / float(height),
        nearVal=0.05,
        farVal=50.0,
        physicsClientId=client_id,
    )

    _, _, rgba, _, _ = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
        physicsClientId=client_id,
    )
    rgba_img = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)
    return cv2.cvtColor(rgba_img[:, :, :3], cv2.COLOR_RGB2BGR)


def main():
    num_drones = 2
    init_xyzs = np.array([
        [0.8, 0.0, 1.0],  # Drone A (Leader) in front
        [0.0, 0.0, 1.0],  # Drone B (Follower) behind, facing +X
    ])
    init_rpys = np.zeros((num_drones, 3))
    #控制仿真环境
    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=num_drones,
        initial_xyzs=init_xyzs,
        initial_rpys=init_rpys,
        physics=Physics.PYB,
        pyb_freq=240,
        ctrl_freq=48,
        gui=True,
    )
    ctrls = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(num_drones)]
    obs, _ = env.reset()

    target_pos = init_xyzs.copy()
    action = np.zeros((num_drones, 4))

    try:
        for step in range(48 * 15):  # 15 seconds at 48 Hz仿真环境中的时间
            for i in range(num_drones):
                action[i], _, _ = ctrls[i].computeControlFromState(
                    control_timestep=env.CTRL_TIMESTEP,
                    state=obs[i],
                    target_pos=target_pos[i],
                )
            obs, _, _, _, _ = env.step(action)

            # Render Drone B camera every 2 control steps (~24 FPS)
            if step % 2 == 0:
                bgr = get_onboard_camera_bgr(obs[1], env.CLIENT)
                cv2.imshow("Drone B Onboard Camera (Press Q to quit)", bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            time.sleep(env.CTRL_TIMESTEP)
            #延时，匹配真实世界的环境
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
