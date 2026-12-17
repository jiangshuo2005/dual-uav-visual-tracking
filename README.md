# Dual-UAV Visual Tracking Simulation (PyBullet + YOLOv1 + IBVS)

A closed-loop dual-drone visual tracking simulation built on **PyBullet** (`gym-pybullet-drones`), featuring a lightweight **YOLOv1** detector in PyTorch and an **Image-Based Visual Servoing (IBVS)** PID controller.

## Architecture

- **Physics & Control**: `240Hz` PyBullet physics simulation (`CF2X` quadrotor) with `48Hz` inner `DSLPIDControl` loop.
- **Onboard Vision (`24Hz`)**: Follower drone (`Drone B`) renders a `448×448` forward-facing RGB camera and runs a compact Darknet-style `YOLOv1Net` (`S=7, B=2, C=1`) on CPU to detect Leader drone (`Drone A`).
- **IBVS Controller (`VisualFollowerController`)**: Computes yaw rate, forward velocity, and vertical velocity from bounding-box center offset `(0.5 - xc, 0.5 - yc)` and scale error `(target_w - w)`, with `0.35m` anti-windup clamping and last-seen-direction search recovery upon target loss.

## Project Structure

- `leader_trajectory.py`: Reference trajectories (`figure8`, etc.) for Leader Drone A.
- `demo_step2_leader.py`: Leader trajectory tracking verification.
- `test_dual_camera.py`: Dual-drone onboard camera rendering test.
- `collect_drone_dataset.py`: Automated dataset collection using PyBullet segmentation masks.
- `yolov1_model.py`: Compact PyTorch `YOLOv1Net` architecture and inference wrapper.
- `train_yolov1.py`: Training pipeline for `YOLOv1Net`.
- `visual_tracker.py`: IBVS `VisualFollowerController` with anti-windup and target re-acquisition.
- `demo_tracking.py`: End-to-end closed-loop dual-drone visual tracking demo.

## Quick Start

```bash
# 1. Install dependencies & gym-pybullet-drones
pip install -r requirements.txt
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
pip install -e gym-pybullet-drones

# 2. Collect dataset & train YOLOv1 (optional if weights are present)
python collect_drone_dataset.py
python train_yolov1.py

# 3. Run closed-loop visual tracking demo
python demo_tracking.py --mode figure8 --detector yolov1 --seconds 20
```
