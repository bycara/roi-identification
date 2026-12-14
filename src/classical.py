"""Classical (learning-free) cell and nucleus detection for Pap smear images.

Nuclei: dark, compact, stained by haematoxylin. Pipeline: grey/stain channel -> smoothing ->
black top-hat (or global / adaptive threshold, or LoG blobs) -> morphological opening/closing -> area and shape filtering ->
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
    nucleus_threshold: str = "tophat"      # key of THRESHOLDS, "adaptive", "tophat" or "log"
    tophat_radius: int = 10                # > nucleus radius (about 6 px at the 1024-px scale)
    log_sigmas: tuple = (2.0, 6.0)         # LoG scale range for blob detection
    log_threshold: float = 0.05
    adaptive_block: int = 51
    adaptive_c: int = 5
    smooth_sigma: float = 1.5
    open_radius: int = 1
    min_nucleus_area: int = 20             # px at 1024-px scale
    max_nucleus_area: int = 600            # median nucleus box is about 12x12 px at this scale
    min_solidity: float = 0.80
    split_touching: bool = True
    min_peak_distance: int = 5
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


def _nucleus_channel(img: np.ndarray, p: Params) -> np.ndarray:
    chan = pp.hematoxylin(img)[..., 0] if p.nucleus_channel == "hematoxylin" else pp.to_gray(img)
    if p.smooth_sigma > 0:
        chan = cv2.GaussianBlur(chan, (0, 0), p.smooth_sigma)
    return chan


def _nuclei_log(chan: np.ndarray, p: Params):
    """Laplacian-of-Gaussian blob detection (Lindeberg, 1998) on the inverted channel."""
    from skimage.feature import blob_log

    inv = 1.0 - chan.astype(np.float32) / 255.0
    blobs = blob_log(inv, min_sigma=p.log_sigmas[0], max_sigma=p.log_sigmas[1], num_sigma=5,
                     threshold=p.log_threshold, overlap=0.3)
    h, w = chan.shape
    labels = np.zeros((h, w), np.int32)
    boxes, scores = [], []
    for k, (y, x, s) in enumerate(blobs, start=1):
        r = s * np.sqrt(2)
        x1, y1, x2, y2 = max(x - r, 0), max(y - r, 0), min(x + r, w - 1), min(y + r, h - 1)
        boxes.append([x1, y1, x2, y2])
        # response: normalised LoG strength at the blob centre
        patch = inv[int(y1):int(y2) + 1, int(x1):int(x2) + 1]
        ring = inv[max(int(y - 2 * r), 0):int(y + 2 * r) + 1, max(int(x - 2 * r), 0):int(x + 2 * r) + 1]
        scores.append(float(np.clip(patch.mean() - ring.mean(), 0, 1)))
        cv2.circle(labels, (int(x), int(y)), max(int(r), 1), k, -1)
    return np.array(boxes, float).reshape(-1, 4), np.array(scores, float), labels


def detect_nuclei(img: np.ndarray, p: Params = Params()):
    """img: RGB uint8 (already preprocessed). Returns (boxes, scores, label image).

    Global thresholds (Otsu, Li, triangle) separate *all* stained material from the background,
    and in Pap smears the cyan/pink cytoplasm is also dark in grey level. ``tophat`` instead uses a
    morphological black top-hat with a structuring element larger than a nucleus, which keeps only
    small dark structures relative to their local surround, then thresholds that response with Otsu.
    ``log`` detects nuclei as Laplacian-of-Gaussian blobs.
    """
    chan = _nucleus_channel(img, p)
    if p.nucleus_threshold == "log":
        return _nuclei_log(chan, p)
    if p.nucleus_threshold == "tophat":
        resp = cv2.morphologyEx(chan, cv2.MORPH_BLACKHAT, _disk(p.tophat_radius))
        mask = resp > threshold_otsu(resp)
        score_img = resp.astype(np.float32) / 255.0
    else:
        mask = _binarize(chan, p.nucleus_threshold, p)
        bg = float(np.median(chan))
        score_img = np.clip((bg - chan.astype(np.float32)) / max(bg, 1), 0, 1)
    if p.open_radius:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disk(p.open_radius)).astype(bool)
    mask = ndi.binary_fill_holes(mask)
    labels = _split(mask, p.min_peak_distance) if p.split_touching else ndi.label(mask)[0]

    boxes, scores = [], []
    out = np.zeros_like(labels)
    k = 0
    for r in regionprops(labels, intensity_image=score_img):
        if not (p.min_nucleus_area <= r.area <= p.max_nucleus_area) or r.solidity < p.min_solidity:
            continue
        y1, x1, y2, x2 = r.bbox
        boxes.append([x1, y1, x2, y2])
        # confidence: local darkness (top-hat or contrast to background) times shape regularity
        scores.append(float(r.intensity_mean * r.solidity))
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
