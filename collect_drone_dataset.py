"""Step 3: Auto-collect Drone A images from Drone B's onboard camera with YOLO bounding-box labels."""

import argparse
import os
import cv2
import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


def render_camera_and_mask(
    pos_b: np.ndarray,
    yaw_b: float,
    client_id: int,
    width: int = 448,
    height: int = 448,
) -> tuple[np.ndarray, np.ndarray]:
    """Render BGR image and segmentation mask from Drone B's perspective."""
    forward = np.array([np.cos(yaw_b), np.sin(yaw_b), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    cam_eye = pos_b + 0.08 * forward
    cam_target = pos_b + 2.0 * forward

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
    return bgr, seg_mask#这里的pybullet在生成仿真图象的时候就会自动以上帝视角语义分割

#换算成标准的yolo归一化格式
def mask_to_yolo_bbox(seg_mask: np.ndarray, target_body_id: int, min_pixels: int = 16) -> tuple[float, float, float, float] | None:
    """Extract normalized (xc, yc, w, h) YOLO bbox for target_body_id from segmentation mask."""
    ys, xs = np.where(seg_mask == target_body_id)
    if len(xs) < min_pixels:
        return None
    h, w = seg_mask.shape
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    xc = ((x_min + x_max) / 2.0) / w
    yc = ((y_min + y_max) / 2.0) / h
    bw = (x_max - x_min + 1) / w
    bh = (y_max - y_min + 1) / h
    return float(xc), float(yc), float(bw), float(bh)


def collect_dataset(out_dir: str = "dataset", num_samples: int = 500, img_size: int = 448, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)#Numpy官方推荐的随机数生成器
    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    vis_dir = os.path.join(out_dir, "preview")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=2,
        initial_xyzs=np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        physics=Physics.PYB,
        gui=False,#无界面形式弹出运行框，速度快
    )
    env.reset()

    drone_a_id = env.DRONE_IDS[0]
    drone_b_id = env.DRONE_IDS[1]

    saved = 0
    attempts = 0
    max_attempts = num_samples * 3

    try:
        while saved < num_samples and attempts < max_attempts:
            attempts += 1
            # Randomize Drone B pose
            pos_b = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.5, 2.0)])
            yaw_b = rng.uniform(-np.pi, np.pi)
            quat_b = p.getQuaternionFromEuler([0.0, 0.0, yaw_b])

            # Place Drone A in front of Drone B at varied distance, lateral offset, and height
            dist = rng.uniform(0.45, 2.2)
            lat = rng.uniform(-0.42 * dist, 0.42 * dist)
            dz = rng.uniform(-0.35 * dist, 0.35 * dist)
            forward_b = np.array([np.cos(yaw_b), np.sin(yaw_b), 0.0])
            left_b = np.array([-np.sin(yaw_b), np.cos(yaw_b), 0.0])
            pos_a = pos_b + dist * forward_b + lat * left_b + np.array([0.0, 0.0, dz])
            pos_a[2] = max(0.25, pos_a[2])

            rpy_a = [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(-np.pi, np.pi)]
            quat_a = p.getQuaternionFromEuler(rpy_a)

            p.resetBasePositionAndOrientation(drone_b_id, pos_b.tolist(), quat_b, physicsClientId=env.CLIENT)
            p.resetBasePositionAndOrientation(drone_a_id, pos_a.tolist(), quat_a, physicsClientId=env.CLIENT)

            bgr, seg = render_camera_and_mask(pos_b, yaw_b, env.CLIENT, width=img_size, height=img_size)
            bbox = mask_to_yolo_bbox(seg, drone_a_id)
            if bbox is None:
                continue

            stem = f"drone_{saved:05d}"
            cv2.imwrite(os.path.join(img_dir, f"{stem}.jpg"), bgr)
            xc, yc, bw, bh = bbox
            with open(os.path.join(lbl_dir, f"{stem}.txt"), "w", encoding="utf-8") as f:
                f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            if saved < 10:
                vis = bgr.copy()
                x1 = int((xc - bw / 2) * img_size)
                y1 = int((yc - bh / 2) * img_size)
                x2 = int((xc + bw / 2) * img_size)
                y2 = int((yc + bh / 2) * img_size)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.imwrite(os.path.join(vis_dir, f"{stem}.jpg"), vis)

            saved += 1
    finally:
        env.close()

    print(f"[Dataset] Saved {saved} labeled images to '{out_dir}/images' and '{out_dir}/labels' (preview in '{out_dir}/preview').")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-collect Drone A dataset with YOLO labels.")
    parser.add_argument("--out-dir", type=str, default="dataset")
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--img-size", type=int, default=448)
    args = parser.parse_args()
    collect_dataset(out_dir=args.out_dir, num_samples=args.num_samples, img_size=args.img_size)
