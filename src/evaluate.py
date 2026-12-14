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


def _match_image(boxes, scores, gt_boxes, iou_thr=0.5, max_dets=300):
    """COCO-style greedy matching for one image and one class: returns (scores, tp flags)."""
    order = np.argsort(-np.asarray(scores), kind="mergesort")[:max_dets]
    boxes, scores = np.asarray(boxes).reshape(-1, 4)[order], np.asarray(scores)[order]
    tp = np.zeros(len(boxes), bool)
    if len(gt_boxes) and len(boxes):
        ious = box_iou(boxes, gt_boxes)
        used = np.zeros(len(gt_boxes), bool)
        for k in range(len(boxes)):
            cand = np.where(used, -1.0, ious[k])
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                used[j] = True; tp[k] = True
    return scores, tp


def _ap_101(scores, tp, n_gt):
    """Area under the 101-point interpolated precision-recall curve (COCO definition)."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    q = np.zeros(101)
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    ok = idx < len(prec)
    q[ok] = prec[idx[ok]]
    return float(q.mean())


def per_image_matches(preds: dict, gt, iou_thr: float = 0.5, max_dets: int = 300) -> dict:
    """{image stem: (scores, tp flags, number of GT boxes)} for the single 'cell' class."""
    out = {}
    for im in gt.dataset["images"]:
        stem = Path(im["file_name"]).stem
        g = np.array([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in gt.imgToAnns[im["id"]])]).reshape(-1, 4)
        p = preds.get(stem, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)})
        sc, tp = _match_image(p["boxes"], p["scores"], g, iou_thr, max_dets)
        out[stem] = (sc, tp, len(g))
    return out


def ap50_from_matches(matches: dict, stems) -> float:
    sc = np.concatenate([matches[s][0] for s in stems]) if len(stems) else np.zeros(0)
    tp = np.concatenate([matches[s][1] for s in stems]) if len(stems) else np.zeros(0, bool)
    return _ap_101(sc, tp, sum(matches[s][2] for s in stems))


def bootstrap_map(pred_sets: dict[str, dict], gt, n: int = 1000, seed: int = 0, metric: str = "mAP50") -> dict:
    """Paired image-level bootstrap of AP50 for several methods on the same test images.

    Detections are matched to ground truth once per image (COCO rules: greedy by score, IoU >= 0.5,
    at most 300 detections per image); each bootstrap sample then only recomputes the
    101-point interpolated AP from the pooled matches, which makes thousands of resamples cheap.
    The same resampled image sets are used for every method, so differences are paired.
    """
    if metric != "mAP50":
        raise ValueError("bootstrap is implemented for AP50 only")
    rng = np.random.default_rng(seed)
    stems = [Path(im["file_name"]).stem for im in gt.dataset["images"]]
    matches = {k: per_image_matches(p, gt) for k, p in pred_sets.items()}
    samples = [rng.choice(len(stems), size=len(stems), replace=True) for _ in range(n)]
    out = {}
    for k, m in matches.items():
        out[k] = np.array([ap50_from_matches(m, [stems[i] for i in idx]) for idx in samples])
    return out


def load_preds(path: str | Path) -> dict:
    d = json.load(open(path))
    return {k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in d.items()}
