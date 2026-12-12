"""Classical (learning-free) cell and nucleus detection for Pap smear images.

Nuclei: dark, compact, stained by haematoxylin. Pipeline: grey/stain channel -> smoothing ->
global or adaptive threshold -> morphological opening/closing -> area and shape filtering ->
distance-transform watershed to split touching nuclei -> bounding boxes.

Cells (cytoplasm): brighter than nuclei but darker / more saturated than the background.
Pipeline: foreground mask by thresholding -> morphology -> marker-controlled watershed seeded
with the detected nuclei (one cell per nucleus) -> bounding boxes. Overlapping cytoplasm is the
known weak point of this approach (see Lu et al., 2015; ISBI overlapping cervical cytology challenge).

Each box gets a confidence score so the same COCO mAP can be computed as for deep detectors.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_li, threshold_otsu, threshold_triangle
from skimage.measure import regionprops
from skimage.segmentation import watershed

from . import preprocess as pp

THRESHOLDS = {
    "otsu": threshold_otsu,       # Otsu (1979)
    "li": threshold_li,           # Li & Tam (1998), minimum cross-entropy
    "triangle": threshold_triangle,  # Zack et al. (1977)
}


@dataclass
class Params:
    nucleus_channel: str = "hematoxylin"   # "gray" or "hematoxylin"
    nucleus_threshold: str = "otsu"        # key of THRESHOLDS or "adaptive"
    adaptive_block: int = 51
    adaptive_c: int = 5
    smooth_sigma: float = 1.5
    open_radius: int = 2
    min_nucleus_area: int = 30             # px at 1024-px scale
    max_nucleus_area: int = 3000
    min_solidity: float = 0.80
    split_touching: bool = True
    min_peak_distance: int = 6
    cell_threshold: str = "triangle"
    min_cell_area: int = 300
    cell_close_radius: int = 5


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _binarize(chan: np.ndarray, method: str, p: Params) -> np.ndarray:
    """Return a mask of *dark* pixels (low values) of a uint8 channel."""
    if method == "adaptive":
        return cv2.adaptiveThreshold(chan, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                     p.adaptive_block | 1, p.adaptive_c).astype(bool)
    return chan < THRESHOLDS[method](chan)


def _split(mask: np.ndarray, min_dist: int) -> np.ndarray:
    dist = ndi.distance_transform_edt(mask)
    lab0, _ = ndi.label(mask)
    peaks = peak_local_max(dist, min_distance=min_dist, labels=lab0, exclude_border=False)
    markers = np.zeros_like(lab0)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return watershed(-dist, markers, mask=mask)


def detect_nuclei(img: np.ndarray, p: Params = Params()):
    """img: RGB uint8 (already preprocessed). Returns (boxes, scores, label image)."""
    chan = pp.hematoxylin(img)[..., 0] if p.nucleus_channel == "hematoxylin" else pp.to_gray(img)
    if p.smooth_sigma > 0:
        chan = cv2.GaussianBlur(chan, (0, 0), p.smooth_sigma)
    mask = _binarize(chan, p.nucleus_threshold, p)
    if p.open_radius:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disk(p.open_radius)).astype(bool)
    mask = ndi.binary_fill_holes(mask)
    labels = _split(mask, p.min_peak_distance) if p.split_touching else ndi.label(mask)[0]

    bg = float(np.median(chan))
    boxes, scores = [], []
    out = np.zeros_like(labels)
    k = 0
    for r in regionprops(labels, intensity_image=chan):
        if not (p.min_nucleus_area <= r.area <= p.max_nucleus_area) or r.solidity < p.min_solidity:
            continue
        y1, x1, y2, x2 = r.bbox
        boxes.append([x1, y1, x2, y2])
        # confidence: darkness relative to background, times shape regularity
        contrast = np.clip((bg - r.intensity_mean) / max(bg, 1), 0, 1)
        scores.append(float(contrast * r.solidity))
        k += 1
        out[labels == r.label] = k
    return np.array(boxes, float).reshape(-1, 4), np.array(scores, float), out


def detect_cells(img: np.ndarray, nuclei_labels: np.ndarray, p: Params = Params()):
    """Marker-controlled watershed of the foreground, seeded by nuclei."""
    gray = cv2.GaussianBlur(pp.to_gray(img), (0, 0), 2)
    fg = _binarize(gray, p.cell_threshold, p)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, _disk(p.cell_close_radius)).astype(bool)
    fg = ndi.binary_fill_holes(fg) | (nuclei_labels > 0)
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, _disk(2))
    markers = nuclei_labels.copy()
    # foreground blobs with no nucleus still become one cell each
    blobs, nb = ndi.label(fg)
    seeded = np.unique(blobs[nuclei_labels > 0])
    nxt = markers.max() + 1
    for b in range(1, nb + 1):
        if b not in seeded:
            ys, xs = np.nonzero(blobs == b)
            markers[ys[len(ys) // 2], xs[len(xs) // 2]] = nxt; nxt += 1
    cells = watershed(grad, markers, mask=fg)
    boxes, scores = [], []
    for r in regionprops(cells):
        if r.area < p.min_cell_area:
            continue
        y1, x1, y2, x2 = r.bbox
        boxes.append([x1, y1, x2, y2])
        scores.append(float(r.solidity))
    return np.array(boxes, float).reshape(-1, 4), np.array(scores, float)


def detect(img: np.ndarray, p: Params = Params(), preprocess=None) -> dict:
    if preprocess is not None:
        img = preprocess(img)
    nb, ns, nl = detect_nuclei(img, p)
    cb, cs = detect_cells(img, nl, p)
    return {"boxes": np.vstack([cb, nb]), "scores": np.concatenate([cs, ns]),
            "labels": np.concatenate([np.zeros(len(cb), int), np.ones(len(nb), int)])}
