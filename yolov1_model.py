"""Lightweight CPU-friendly PyTorch YOLOv1 implementation (S=7, B=2, C=1)."""

import cv2
import numpy as np
import torch
import torch.nn as nn


def compute_iou_xywh(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """Compute IoU between boxes of shape (..., 4) in normalized (xc, yc, w, h) format."""
    b1_x1 = box1[..., 0] - box1[..., 2] / 2.0
    b1_y1 = box1[..., 1] - box1[..., 3] / 2.0
    b1_x2 = box1[..., 0] + box1[..., 2] / 2.0
    b1_y2 = box1[..., 1] + box1[..., 3] / 2.0

    b2_x1 = box2[..., 0] - box2[..., 2] / 2.0
    b2_y1 = box2[..., 1] - box2[..., 3] / 2.0
    b2_x2 = box2[..., 0] + box2[..., 2] / 2.0
    b2_y2 = box2[..., 1] + box2[..., 3] / 2.0

    inter_x1 = torch.maximum(b1_x1, b2_x1)
    inter_y1 = torch.maximum(b1_y1, b2_y1)
    inter_x2 = torch.minimum(b1_x2, b2_x2)
    inter_y2 = torch.minimum(b1_y2, b2_y2)

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0.0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0.0)
    inter_area = inter_w * inter_h

    area1 = torch.clamp(b1_x2 - b1_x1, min=0.0) * torch.clamp(b1_y2 - b1_y1, min=0.0)
    area2 = torch.clamp(b2_x2 - b2_x1, min=0.0) * torch.clamp(b2_y2 - b2_y1, min=0.0)
    union = area1 + area2 - inter_area + 1e-6
    return inter_area / union


class ConvBlock(nn.Module):
    """Standard Conv2d + BatchNorm + LeakyReLU block used in Darknet/YOLOv1."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class YOLOv1Net(nn.Module):
    """Compact Darknet-style YOLOv1 network outputting (N, S, S, B*5 + C)."""

    def __init__(self, S: int = 7, B: int = 2, C: int = 1) -> None:
        super().__init__()
        self.S = S
        self.B = B
        self.C = C

        self.features = nn.Sequential(
            ConvBlock(3, 16, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            ConvBlock(16, 32, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            ConvBlock(32, 64, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            ConvBlock(64, 128, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            ConvBlock(128, 256, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            ConvBlock(256, 256, 3, 1, 1),
            ConvBlock(256, 128, 1, 1, 0),
            ConvBlock(128, 256, 3, 1, 1),
            nn.AdaptiveAvgPool2d((S, S)),
        )
        self.head = nn.Conv2d(256, B * 5 + C, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        out = self.head(feat)  # (N, B*5 + C, S, S)
        out = out.permute(0, 2, 3, 1)  # (N, S, S, B*5 + C)
        return torch.sigmoid(out)


class YOLOv1Loss(nn.Module):
    """Classic YOLOv1 5-part loss with coordinate, confidence, and class terms."""

    def __init__(self, S: int = 7, B: int = 2, C: int = 1, lambda_coord: float = 5.0, lambda_noobj: float = 0.5) -> None:
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_coord = lambda_coord#坐标误差权重放大 5 倍
        self.lambda_noobj = lambda_noobj#无目标误差
        self.mse = nn.MSELoss(reduction="sum")

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        preds:  (N, S, S, B*5 + C) -> per box: [x_cell, y_cell, w, h, conf], then class probs
        target: (N, S, S, 5 + C)   -> [x_cell, y_cell, w, h, obj_mask, cls_0, ...]
        """
        N = preds.shape[0]
        exists_box = target[..., 4:5]  # (N, S, S, 1)

        # Convert cell-relative (x_cell, y_cell) to image-relative (xc, yc) for IoU comparison
        #对齐坐标系
        grid_y, grid_x = torch.meshgrid(
            torch.arange(self.S, device=preds.device, dtype=preds.dtype),
            torch.arange(self.S, device=preds.device, dtype=preds.dtype),
            indexing="ij",
        )
        grid_xy = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, S, S, 2)

        gt_box_img = torch.cat(
            [(target[..., 0:2] + grid_xy) / self.S, target[..., 2:4]],
            dim=-1,
        )

        ious = []
        for b in range(self.B):
            start = b * 5
            pred_box_img = torch.cat(
                [(preds[..., start:start + 2] + grid_xy) / self.S, preds[..., start + 2:start + 4]],
                dim=-1,
            )
            ious.append(compute_iou_xywh(pred_box_img, gt_box_img).unsqueeze(0))

        ious = torch.cat(ious, dim=0)  # (B, N, S, S)
        _, best_box = torch.max(ious, dim=0)  # (N, S, S)

        # Select responsible box predictions算没被选中的框 & 背景格子的置信度惩罚
        box_preds = torch.zeros_like(preds[..., 0:5])
        noobj_conf_loss = 0.0
        for b in range(self.B):
            mask_b = (best_box == b).unsqueeze(-1).float()
            start = b * 5
            box_preds += mask_b * preds[..., start:start + 5]
            # Non-responsible box in object cell or any box in no-object cell
            noobj_mask = 1.0 - exists_box * mask_b
            noobj_conf_loss += self.mse(noobj_mask * preds[..., start + 4:start + 5], torch.zeros_like(exists_box))

        # 1. Coordinate loss (xy + sqrt(wh))
        pred_xy = exists_box * box_preds[..., 0:2]
        gt_xy = exists_box * target[..., 0:2]
        xy_loss = self.mse(pred_xy, gt_xy)#中心点误差

        pred_wh = exists_box * torch.sqrt(torch.clamp(box_preds[..., 2:4], min=1e-6))
        gt_wh = exists_box * torch.sqrt(torch.clamp(target[..., 2:4], min=1e-6))
        wh_loss = self.mse(pred_wh, gt_wh)#宽高误差

        # 2. Object confidence loss有物体置信度高
        obj_conf_loss = self.mse(exists_box * box_preds[..., 4:5], exists_box)

        # 3. Class probability loss类别概率误差
        cls_loss = self.mse(exists_box * preds[..., self.B * 5:], exists_box * target[..., 5:])

        total_loss = (
            self.lambda_coord * (xy_loss + wh_loss)
            + obj_conf_loss
            + self.lambda_noobj * noobj_conf_loss
            + cls_loss
        ) / N
        return total_loss


class YOLOv1Detector:
    """Real-time CPU inference wrapper for Drone A detection."""

    def __init__(self, weights_path: str, img_size: int = 224, conf_thresh: float = 0.35) -> None:
        self.device = torch.device("cpu")
        self.img_size = img_size
        self.conf_thresh = conf_thresh

        ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.S = ckpt.get("S", 7)
        self.B = ckpt.get("B", 2)
        self.C = ckpt.get("C", 1)

        self.model = YOLOv1Net(S=self.S, B=self.B, C=self.C).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()#推理模式，关闭权重更新

    def detect(self, bgr_img: np.ndarray) -> tuple[float, float, float, float, float] | None:
        """Return best (xc, yc, w, h, conf) in [0, 1] or None if below threshold."""
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

        with torch.no_grad():
            pred = self.model(tensor)[0]  # (S, S, B*5 + C)

        best_score = 0.0
        best_box = None
        cls_prob = pred[..., self.B * 5]

        for b in range(self.B):
            start = b * 5
            scores = pred[..., start + 4] * cls_prob
            max_idx = int(torch.argmax(scores).item())
            score = float(scores.reshape(-1)[max_idx].item())
            if score > best_score and score >= self.conf_thresh:
                row = max_idx // self.S
                col = max_idx % self.S
                cell = pred[row, col]
                xc = (col + float(cell[start].item())) / self.S
                yc = (row + float(cell[start + 1].item())) / self.S
                w = float(cell[start + 2].item())
                h = float(cell[start + 3].item())
                best_score = score
                best_box = (xc, yc, w, h, score)

        return best_box
