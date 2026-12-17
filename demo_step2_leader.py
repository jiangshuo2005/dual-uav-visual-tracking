"""Step 2 demo: Leader Drone A flies preset trajectories while Drone B hovers and observes."""

import argparse
import time
import cv2
import numpy as np

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from leader_trajectory import get_leader_target
from test_dual_camera import get_onboard_camera_bgr


def run_demo(mode: str = "figure8", seconds: float = 20.0, gui: bool = True) -> None:
    num_drones = 2
    init_xyzs = np.array([
        [0.8, 0.0, 1.0],  # Drone A (Leader)
        [0.0, 0.0, 1.0],  # Drone B (Observer)
    ])
    init_rpys = np.zeros((num_drones, 3))

    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=num_drones,
        initial_xyzs=init_xyzs,
        initial_rpys=init_rpys,
        physics=Physics.PYB,
        pyb_freq=240,
        ctrl_freq=48,
        gui=gui,
    )
    ctrls = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(num_drones)]
    obs, _ = env.reset()

    action = np.zeros((num_drones, 4))
    pos_errors = []
    total_steps = int(48 * seconds)

    try:
        for step in range(total_steps):
            t = step * env.CTRL_TIMESTEP
            target_a_pos, target_a_yaw = get_leader_target(t, mode=mode)

            # Drone A tracks preset trajectory
            action[0], _, _ = ctrls[0].computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[0],
                target_pos=target_a_pos,
                target_rpy=np.array([0.0, 0.0, target_a_yaw]),
            )
            # Drone B hovers at [0, 0, 1] as observer
            action[1], _, _ = ctrls[1].computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[1],
                target_pos=init_xyzs[1],
            )

            obs, _, _, _, _ = env.step(action)
            pos_errors.append(float(np.linalg.norm(obs[0, 0:3] - target_a_pos)))

            if gui and step % 2 == 0:
                bgr = get_onboard_camera_bgr(obs[1], env.CLIENT)
                cv2.putText(
                    bgr,
                    f"Mode: {mode} | t={t:.1f}s",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Drone B Observer View (Press Q to quit)", bgr)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break

            if gui:
                time.sleep(env.CTRL_TIMESTEP)
    finally:
        if gui:
            cv2.destroyAllWindows()
        env.close()

    print(
        f"[Step 2 Verification] mode={mode}, steps={len(pos_errors)}, "
        f"mean_pos_err={np.mean(pos_errors):.4f} m, max_pos_err={np.max(pos_errors):.4f} m"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: Leader Drone A preset trajectory demo.")
    parser.add_argument("--mode", type=str, default="figure8", choices=["hover", "line", "circle", "figure8"])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--no-gui", action="store_true", help="Run headless without GUI/OpenCV windows.")
    args = parser.parse_args()
    run_demo(mode=args.mode, seconds=args.seconds, gui=not args.no_gui)
