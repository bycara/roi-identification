"""Shared detection metrics so classical and deep detectors are scored identically.

Predictions are lists of dicts per image: {"boxes": (N,4) x1y1x2y2, "scores": (N,), "labels": (N,)}
with labels indexing ``ccedd.CLASSES`` (0 = cell, 1 = nucleus). Ground truth comes from the COCO
json written by ``ccedd.export_coco``.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np


def load_coco_gt(path: str | Path):
    from pycocotools.coco import COCO

    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(path))


def to_coco_dets(preds: dict[str, dict], gt) -> list[dict]:
    """``preds`` maps image file stem -> prediction dict."""
    name_to_id = {Path(im["file_name"]).stem: im["id"] for im in gt.dataset["images"]}
    dets = []
    for stem, p in preds.items():
        iid = name_to_id[stem]
        for (x1, y1, x2, y2), s, c in zip(np.asarray(p["boxes"]).reshape(-1, 4), p["scores"], p["labels"]):
            dets.append({"image_id": iid, "category_id": int(c) + 1,
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return dets


def coco_map(preds: dict[str, dict], gt, per_class: bool = True, max_dets: int = 300) -> dict:
    """COCO-style AP. Returns mAP50-95, mAP50, mAP75 and AR, overall and per class."""
    from pycocotools.cocoeval import COCOeval

    dets = to_coco_dets(preds, gt)
    out = {}
    cats = [(None, "all")] + ([(c["id"], c["name"]) for c in gt.dataset["categories"]] if per_class else [])
    for cid, cname in cats:
        if not dets:
            out[cname] = {"mAP50-95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "AR": 0.0}
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(dets)
            ev = COCOeval(gt, dt, "bbox")
            ev.params.maxDets = [10, 100, max_dets]
            if cid is not None:
                ev.params.catIds = [cid]
            ev.evaluate(); ev.accumulate(); ev.summarize()
        s = ev.stats
        out[cname] = {"mAP50-95": s[0], "mAP50": s[1], "mAP75": s[2], "AR": s[8]}
    return out


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def prf_at_iou(preds: dict[str, dict], gt, iou: float = 0.5, score_thr: float = 0.0) -> dict:
    """Greedy one-to-one matching per class; precision, recall, F1 at a fixed IoU."""
    name_to_id = {Path(im["file_name"]).stem: im["id"] for im in gt.dataset["images"]}
    res = {}
    for cat in gt.dataset["categories"]:
        tp = fp = fn = 0
        for stem, iid in name_to_id.items():
            g = [x["bbox"] for x in gt.imgToAnns[iid] if x["category_id"] == cat["id"]]
            g = np.array([[x, y, x + w, y + h] for x, y, w, h in g]).reshape(-1, 4)
            p = preds.get(stem, {"boxes": np.zeros((0, 4)), "scores": [], "labels": []})
            m = (np.asarray(p["labels"]) == cat["id"] - 1) & (np.asarray(p["scores"]) >= score_thr)
            pb = np.asarray(p["boxes"]).reshape(-1, 4)[m]
            ps = np.asarray(p["scores"])[m]
            pb = pb[np.argsort(-ps)]
            used = np.zeros(len(g), bool)
            if len(g) and len(pb):
                ious = box_iou(pb, g)
                for k in range(len(pb)):
                    j = np.argmax(np.where(used, -1, ious[k]))
                    if ious[k, j] >= iou and not used[j]:
                        used[j] = True; tp += 1
                    else:
                        fp += 1
            else:
                fp += len(pb)
            fn += int((~used).sum())
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        res[cat["name"]] = {"precision": P, "recall": R, "F1": 2 * P * R / max(P + R, 1e-9), "TP": tp, "FP": fp, "FN": fn}
    return res


def flatten(metrics: dict, prefix: str = "") -> dict:
    return {f"{prefix}{k}/{m}": v for k, d in metrics.items() for m, v in d.items()}


def _subset_gt(gt, image_ids):
    """COCO object restricted to ``image_ids`` (duplicates get new ids, for bootstrap)."""
    from pycocotools.coco import COCO

    imgs = {im["id"]: im for im in gt.dataset["images"]}
    ds = {"images": [], "annotations": [], "categories": gt.dataset["categories"]}
    remap = []
    aid = 1
    for new_id, iid in enumerate(image_ids, start=1):
        ds["images"].append({**imgs[iid], "id": new_id})
        for a in gt.imgToAnns[iid]:
            ds["annotations"].append({**a, "id": aid, "image_id": new_id}); aid += 1
        remap.append((iid, new_id))
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(); c.dataset = ds; c.createIndex()
    return c, remap


def bootstrap_map(pred_sets: dict[str, dict], gt, n: int = 200, seed: int = 0, metric: str = "mAP50") -> dict:
    """Paired image-level bootstrap of COCO mAP for several methods on the same test images.

    Returns {method: np.array of n bootstrap values}. Using the same resampled image sets for
    every method makes differences between methods paired.
    """
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(seed)
    ids = [im["id"] for im in gt.dataset["images"]]
    id_to_stem = {im["id"]: Path(im["file_name"]).stem for im in gt.dataset["images"]}
    out = {k: [] for k in pred_sets}
    idx = {"mAP50-95": 0, "mAP50": 1, "mAP75": 2}[metric]
    for _ in range(n):
        sample = list(rng.choice(ids, size=len(ids), replace=True))
        sub, remap = _subset_gt(gt, sample)
        for name, preds in pred_sets.items():
            dets = []
            for old, new in remap:
                p = preds.get(id_to_stem[old])
                if p is None:
                    continue
                for (x1, y1, x2, y2), s, c in zip(np.asarray(p["boxes"]).reshape(-1, 4), p["scores"], p["labels"]):
                    dets.append({"image_id": new, "category_id": int(c) + 1,
                                 "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
            if not dets:
                out[name].append(0.0); continue
            with contextlib.redirect_stdout(io.StringIO()):
                e = COCOeval(sub, sub.loadRes(dets), "bbox"); e.params.maxDets = [10, 100, 300]
                e.evaluate(); e.accumulate(); e.summarize()
            out[name].append(e.stats[idx])
    return {k: np.asarray(v) for k, v in out.items()}


def load_preds(path: str | Path) -> dict:
    d = json.load(open(path))
    return {k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in d.items()}
