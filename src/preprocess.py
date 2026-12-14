"""Classical image preprocessing for Pap smear images.

Every function takes and returns an RGB uint8 image so steps can be chained and used
as a ``transform`` when exporting datasets. ``PIPELINES`` holds the named variants
compared in the project (raw vs. preprocessed ablation).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.color import rgb2hed


# ----------------------------------------------------------------------- single steps
def clahe_lab(img: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization on the L channel of Lab."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gaussian(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def median(img: np.ndarray, k: int = 5) -> np.ndarray:
    return cv2.medianBlur(img, k)


def bilateral(img: np.ndarray, d: int = 9, sigma_color: float = 50, sigma_space: float = 50) -> np.ndarray:
    """Edge-preserving smoothing (Tomasi & Manduchi, 1998)."""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def nl_means(img: np.ndarray, h: float = 7) -> np.ndarray:
    """Non-local means denoising (Buades et al., 2005)."""
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale each channel to the same mean."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def reinhard(img: np.ndarray, target_mean=(170.0, 135.0, 120.0), target_std=(35.0, 8.0, 8.0)) -> np.ndarray:
    """Reinhard et al. (2001) colour transfer in Lab space to a fixed target.

    Use ``fit_reinhard_target`` on training images to get dataset-level targets.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = (lab - m) / s * np.asarray(target_std) + np.asarray(target_mean)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def fit_reinhard_target(images: list[np.ndarray]) -> tuple[tuple, tuple]:
    labs = [cv2.cvtColor(i, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32) for i in images]
    means = np.mean([l.mean(0) for l in labs], axis=0)
    stds = np.mean([l.std(0) for l in labs], axis=0)
    return tuple(means), tuple(stds)


def hematoxylin(img: np.ndarray) -> np.ndarray:
    """Colour deconvolution (Ruifrok & Johnston, 2001); returns the haematoxylin channel.

    The Papanicolaou stain uses haematoxylin for nuclei, so this channel highlights
    nuclear material. Returned as a 3-channel uint8 image (dark = more stain) so
    detectors expecting RGB input still work.
    """
    h = rgb2hed(img)[..., 0]
    lo, hi = np.percentile(h, (0.5, 99.5))
    h = np.clip((h - lo) / max(hi - lo, 1e-6), 0, 1)
    g = (255 * (1 - h)).astype(np.uint8)
    return np.dstack([g, g, g])


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def compose(*fns):
    def f(img):
        for fn in fns:
            img = fn(img)
        return img
    f.__name__ = "+".join(fn.__name__ for fn in fns)
    return f


def identity(img: np.ndarray) -> np.ndarray:
    return img


PIPELINES = {
    "raw": identity,
    "clahe": clahe_lab,
    "bilateral+clahe": compose(bilateral, clahe_lab),
    "nlmeans+clahe": compose(nl_means, clahe_lab),
    "grayworld+clahe": compose(gray_world, clahe_lab),
    "hematoxylin": hematoxylin,
}


# ---------------------------------------------------------------- quality measures
def rms_contrast(gray: np.ndarray) -> float:
    return float((gray.astype(np.float32) / 255).std())


def entropy(gray: np.ndarray) -> float:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian (higher = more high-frequency detail / noise)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def class_separability(img_or_gray: np.ndarray, polygons, labels=None, scale: float = 1.0) -> dict:
    """Fisher-style separation between annotated cells and background.

    Returns |mu_cell - mu_bg| / sqrt(var_cell + var_bg) for the grey level and, for RGB input, also
    for the colour distance to the background (see ``classical.background_distance``). Higher means
    cells are easier to separate from the background by that feature alone.
    """
    gray = to_gray(img_or_gray) if img_or_gray.ndim == 3 else img_or_gray
    h, w = gray.shape
    cell = np.zeros((h, w), np.uint8)
    for p in polygons:
        pts = np.round(np.asarray(p) * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(cell, [pts], 1)

    def fisher(feat):
        a, b = feat[cell == 1].astype(np.float32), feat[cell == 0].astype(np.float32)
        if len(a) < 10 or len(b) < 10:
            return float("nan")
        return float(abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var() + 1e-6))

    out = {"cell_vs_background_grey": fisher(gray)}
    if img_or_gray.ndim == 3:
        from .classical import background_distance
        out["cell_vs_background_colour"] = fisher(background_distance(img_or_gray))
    return out
