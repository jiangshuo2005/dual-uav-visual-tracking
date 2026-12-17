"""Train lightweight YOLOv1 on the auto-collected Drone A dataset (CPU-friendly)."""

import argparse
import glob
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from yolov1_model import YOLOv1Net, YOLOv1Loss, compute_iou_xywh


class DroneYOLODataset(Dataset):
    """Loads (image, label) pairs and encodes them into SxS YOLOv1 target tensors."""

    def __init__(self, img_paths: list[str], lbl_dir: str, S: int = 7, C: int = 1, img_size: int = 224, augment: bool = False) -> None:
        self.img_paths = img_paths
        self.lbl_dir = lbl_dir
        self.S = S
        self.C = C
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(self.lbl_dir, f"{stem}.txt")

        bgr = cv2.imread(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        with open(lbl_path, "r", encoding="utf-8") as f:
            parts = f.readline().strip().split()
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])

        if self.augment:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                xc = 1.0 - xc
            # Mild brightness/contrast jitter
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-12.0, 12.0)
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

        target = torch.zeros((self.S, self.S, 5 + self.C), dtype=torch.float32)
        col = min(self.S - 1, max(0, int(xc * self.S)))
        row = min(self.S - 1, max(0, int(yc * self.S)))
        x_cell = xc * self.S - col
        y_cell = yc * self.S - row

        target[row, col, 0:4] = torch.tensor([x_cell, y_cell, bw, bh], dtype=torch.float32)
        target[row, col, 4] = 1.0
        target[row, col, 5 + cls_id] = 1.0

        gt_box = torch.tensor([xc, yc, bw, bh], dtype=torch.float32)
        return img_tensor, target, gt_box


def evaluate_val(model: YOLOv1Net, loader: DataLoader, S: int = 7, B: int = 2) -> tuple[float, float]:
    """Compute mean IoU and recall@0.5 on validation set."""
    model.eval()
    ious = []
    hits_50 = 0
    total = 0

    with torch.no_grad():
        for imgs, _, gt_boxes in loader:
            preds = model(imgs)
            for n in range(preds.shape[0]):
                pred = preds[n]
                cls_prob = pred[..., B * 5]
                best_score = -1.0
                best_xywh = None
                for b in range(B):
                    start = b * 5
                    scores = pred[..., start + 4] * cls_prob
                    max_idx = int(torch.argmax(scores).item())
                    score = float(scores.reshape(-1)[max_idx].item())
                    if score > best_score:
                        row = max_idx // S
                        col = max_idx % S
                        cell = pred[row, col]
                        xc = (col + float(cell[start].item())) / S
                        yc = (row + float(cell[start + 1].item())) / S
                        w = float(cell[start + 2].item())
                        h = float(cell[start + 3].item())
                        best_score = score
                        best_xywh = torch.tensor([xc, yc, w, h], dtype=torch.float32)
                iou = float(compute_iou_xywh(best_xywh, gt_boxes[n]).item())
                ious.append(iou)
                if iou >= 0.5:
                    hits_50 += 1
                total += 1

    return float(np.mean(ious)), (hits_50 / max(1, total)) * 100.0


def train(data_dir: str = "dataset", out_weights: str = "yolov1_drone.pth", epochs: int = 35, batch_size: int = 16, img_size: int = 224) -> None:
    torch.set_num_threads(max(1, os.cpu_count() or 4))

    img_paths = sorted(glob.glob(os.path.join(data_dir, "images", "*.jpg")))
    if not img_paths:
        raise FileNotFoundError(f"No images found in {os.path.join(data_dir, 'images')}")

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(img_paths))
    split = int(0.85 * len(img_paths))
    train_paths = [img_paths[i] for i in indices[:split]]
    val_paths = [img_paths[i] for i in indices[split:]]

    lbl_dir = os.path.join(data_dir, "labels")
    train_ds = DroneYOLODataset(train_paths, lbl_dir, img_size=img_size, augment=True)
    val_ds = DroneYOLODataset(val_paths, lbl_dir, img_size=img_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    S, B, C = 7, 2, 1
    model = YOLOv1Net(S=S, B=B, C=C)
    criterion = YOLOv1Loss(S=S, B=B, C=C)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_iou = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, targets, _ in train_loader:
            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * imgs.shape[0]

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        if epoch % 5 == 0 or epoch == epochs:
            val_iou, val_r50 = evaluate_val(model, val_loader, S=S, B=B)
            print(f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | val_mean_IoU={val_iou:.3f} | val_Recall@0.5={val_r50:.1f}%")
            if val_iou >= best_iou:
                best_iou = val_iou
                torch.save(
                    {
                        "S": S,
                        "B": B,
                        "C": C,
                        "img_size": img_size,
                        "model_state_dict": model.state_dict(),
                        "val_mean_iou": val_iou,
                    },
                    out_weights,
                )

    print(f"[Training Done] Best val_mean_IoU={best_iou:.3f}. Weights saved to '{out_weights}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv1 for Drone A detection on CPU.")
    parser.add_argument("--data-dir", type=str, default="dataset")
    parser.add_argument("--out", type=str, default="yolov1_drone.pth")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()
    train(data_dir=args.data_dir, out_weights=args.out, epochs=args.epochs, batch_size=args.batch_size, img_size=args.img_size)
