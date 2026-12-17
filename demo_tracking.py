"""Closed-loop dual-drone visual tracking demo (Leader A + Follower B)."""

import argparse
import time
import cv2
import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from leader_trajectory import get_leader_target
from collect_drone_dataset import mask_to_yolo_bbox
from visual_tracker import VisualFollowerController
from yolov1_model import YOLOv1Detector


def render_b_camera(state_b: np.ndarray, client_id: int, width: int = 448, height: int = 448) -> tuple[np.ndarray, np.ndarray]:
    """Render BGR image and segmentation mask from Drone B's actual 3D pose."""
    pos = state_b[0:3]
    quat = state_b[3:7]
    rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)

    forward = rot @ np.array([1.0, 0.0, 0.0])
    up = rot @ np.array([0.0, 0.0, 1.0])

    cam_eye = pos + 0.08 * forward
    cam_target = pos + 2.0 * forward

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
    _, _, rgba, _, seg = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
        physicsClientId=client_id,
    )
    rgba_img = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)
    bgr = cv2.cvtColor(rgba_img[:, :, :3], cv2.COLOR_RGB2BGR)
    seg_mask = np.asarray(seg, dtype=np.int32).reshape(height, width)
    return bgr, seg_mask


def run_tracking(
    mode: str = "figure8",
    detector: str = "yolov1",
    weights: str = "yolov1_drone.pth",
    seconds: float = 20.0,
    gui: bool = True,
) -> None:
    yolo_detector = YOLOv1Detector(weights) if detector == "yolov1" else None

    num_drones = 2
    init_xyzs = np.array([
        [0.8, 0.0, 1.0],  # Drone A (Leader)
        [0.0, 0.0, 1.0],  # Drone B (Follower)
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

    follower = VisualFollowerController(init_pos=init_xyzs[1], init_yaw=0.0)
    drone_a_id = env.DRONE_IDS[0]

    action = np.zeros((num_drones, 4))
    bbox = None
    dists = []
    center_errs = []
    detected_frames = 0
    total_vis_frames = 0

    try:
        for step in range(int(48 * seconds)):
            t = step * env.CTRL_TIMESTEP
            target_a_pos, target_a_yaw = get_leader_target(t, mode=mode)

            # Run visual detection at 24 Hz (every 2 control steps)
            if step % 2 == 0:
                total_vis_frames += 1
                bgr, seg_mask = render_b_camera(obs[1], env.CLIENT, width=448, height=448)
                if yolo_detector is not None:
                    bbox = yolo_detector.detect(bgr)
                else:
                    raw_box = mask_to_yolo_bbox(seg_mask, drone_a_id)
                    bbox = (*raw_box, 1.0) if raw_box is not None else None
                if bbox is not None:
                    detected_frames += 1
                    center_errs.append(float(np.hypot(bbox[0] - 0.5, bbox[1] - 0.5)))

                if gui:
                    vis = bgr.copy()
                    h, w = vis.shape[:2]
                    cv2.drawMarker(vis, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 16, 1)
                    if bbox is not None:
                        xc, yc, bw, bh, conf = bbox
                        x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
                        x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(vis, f"drone {conf:.2f}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    dist_ab = float(np.linalg.norm(obs[0, 0:3] - obs[1, 0:3]))
                    cv2.putText(vis, f"Mode:{mode} Dist:{dist_ab:.2f}m", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.imshow("Drone B Tracking View (Press Q to quit)", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

            target_b_pos, target_b_yaw = follower.update(obs[1], bbox, env.CTRL_TIMESTEP)

            action[0], _, _ = ctrls[0].computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[0],
                target_pos=target_a_pos,
                target_rpy=np.array([0.0, 0.0, target_a_yaw]),
            )
            action[1], _, _ = ctrls[1].computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[1],
                target_pos=target_b_pos,
                target_rpy=np.array([0.0, 0.0, target_b_yaw]),
            )

            obs, _, _, _, _ = env.step(action)
            dists.append(float(np.linalg.norm(obs[0, 0:3] - obs[1, 0:3])))

            if gui:
                time.sleep(env.CTRL_TIMESTEP)
    finally:
        if gui:
            cv2.destroyAllWindows()
        env.close()

    det_rate = (detected_frames / max(1, total_vis_frames)) * 100.0
    mean_cerr = np.mean(center_errs) if center_errs else float("nan")
    print(
        f"[Tracking Summary] mode={mode}, det_rate={det_rate:.1f}%, "
        f"mean_dist={np.mean(dists):.3f} m (min={np.min(dists):.3f}, max={np.max(dists):.3f}), "
        f"mean_center_err={mean_cerr:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Closed-loop dual-drone visual tracking demo.")
    #修改参数
    parser.add_argument("--mode", type=str, default="figure8", choices=["hover", "line", "circle", "figure8"])
    parser.add_argument("--detector", type=str, default="yolov1", choices=["mask", "yolov1"])
    parser.add_argument("--weights", type=str, default="yolov1_drone.pth")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()
    run_tracking(mode=args.mode, detector=args.detector, weights=args.weights, seconds=args.seconds, gui=not args.no_gui)
