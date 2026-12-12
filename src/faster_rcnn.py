"""Faster R-CNN (Ren et al., 2015) fine-tuning with torchvision, on the YOLO-format export.

Uses ``fasterrcnn_resnet50_fpn_v2`` (Li et al., 2021 improvements) with COCO weights and a
new 3-way box predictor (background, cell, nucleus).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class YoloDataset(Dataset):
    def __init__(self, root: str | Path, split: str, train: bool = False):
        self.images = sorted((Path(root) / "images" / split).glob("*.png"))
        self.labels = Path(root) / "labels" / split
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        p = self.images[i]
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        rows = np.loadtxt(self.labels / f"{p.stem}.txt", ndmin=2) if (self.labels / f"{p.stem}.txt").stat().st_size else np.zeros((0, 5))
        c = rows[:, 0].astype(int)
        cx, cy, w, h = rows[:, 1] * W, rows[:, 2] * H, rows[:, 3] * W, rows[:, 4] * H
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) if len(rows) else np.zeros((0, 4))
        if self.train:  # flips: cytology has no canonical orientation
            if np.random.rand() < 0.5:
                img = img[:, ::-1]; boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
            if np.random.rand() < 0.5:
                img = img[::-1]; boxes[:, [1, 3]] = H - boxes[:, [3, 1]]
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor(c + 1, dtype=torch.int64)}
        return t, target, p.stem


def collate(b):
    return tuple(zip(*b))


def build_model(num_classes: int = 3, min_size: int = 768, max_size: int = 1024, pretrained: bool = True):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None,
                                   min_size=min_size, max_size=max_size, box_detections_per_img=300,
                                   box_score_thresh=0.001)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
    return m


@torch.no_grad()
def predict(model, ds: Dataset, device, batch_size: int = 4) -> dict:
    model.eval()
    out, times = {}, []
    for imgs, _, stems in DataLoader(ds, batch_size=batch_size, collate_fn=collate, num_workers=2):
        imgs = [i.to(device) for i in imgs]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        res = model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) / len(imgs))
        for s, r in zip(stems, res):
            out[s] = {"boxes": r["boxes"].cpu().numpy(), "scores": r["scores"].cpu().numpy(),
                      "labels": r["labels"].cpu().numpy() - 1}
    return out, float(np.mean(times))


def train(root, epochs: int = 24, batch_size: int = 4, lr: float = 0.01, device=None, val_fn=None,
          out_path: str | Path | None = None, pretrained: bool = True, seed: int = 0):
    """SGD + cosine schedule + AMP. ``val_fn(preds) -> float`` selects the best epoch."""
    torch.manual_seed(seed); np.random.seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=pretrained).to(device)
    dl = DataLoader(YoloDataset(root, "train", train=True), batch_size=batch_size, shuffle=True,
                    collate_fn=collate, num_workers=2, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    total = epochs * len(dl)
    warm = min(300, total // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    val_ds = YoloDataset(root, "val")
    history, best = [], -1.0
    for ep in range(epochs):
        model.train(); t0 = time.time(); losses = []
        for imgs, tgts, _ in dl:
            imgs = [i.to(device) for i in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = sum(model(imgs, tgts).values())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
        rec = {"epoch": ep + 1, "loss": float(np.mean(losses)), "time": time.time() - t0}
        if val_fn is not None:
            preds, _ = predict(model, val_ds, device)
            rec["val"] = val_fn(preds)
            if rec["val"] > best and out_path:
                best = rec["val"]; torch.save(model.state_dict(), out_path)
        elif out_path:
            torch.save(model.state_dict(), out_path)
        history.append(rec); print(rec)
    if out_path and Path(out_path).exists():
        model.load_state_dict(torch.load(out_path, map_location=device))
    return model, history
