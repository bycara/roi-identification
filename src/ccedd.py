"""CCEDD dataset utilities: download, parse LabelMe contours, build boxes, split, export.

CCEDD (Liu et al., Frontiers in Neuroinformatics 2022, https://github.com/nachifur/LLPC)
ships Pap smear images (PNG, 2048x1536) and LabelMe-style JSON files whose ``shapes``
hold polygon outlines of cytoplasm and nuclei. We turn each outline into an
axis-aligned bounding box. The project detects **cells only**: nucleus outlines (label ``kernel``)
are recognised so they can be counted and checked, then dropped before export.

Terms of use forbid redistributing the images, so the data is downloaded at run time
and never committed to the repository.
"""
from __future__ import annotations

import json
import random
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CCEDD_URL = (
    "https://mailustceducn-my.sharepoint.com/:u:/g/personal/nachifur_mail_ustc_edu_cn/"
    "EX0v39dd8kRDhavIoFqxHyoBuqXql9sdPXoyaWptsUvfKw?e=8lMSga&download=1"
)
ALL_CLASSES = ["cell", "nucleus"]   # what the annotation files contain
CLASSES = ["cell"]                  # what we detect

# Label strings that clearly name a class. Anything else falls back to geometry.
_NUCLEUS_WORDS = ("nucle", "kernel", "nuc", "核")
_CELL_WORDS = ("cyto", "cell", "plasm", "质", "细胞")


# --------------------------------------------------------------------------- download
def download_ccedd(dest: str | Path, url: str = CCEDD_URL, local_zip: str | Path | None = None) -> Path:
    """Download (or reuse) the CCEDD archive and extract every nested zip under ``dest``.

    If the automatic download fails (the host is a SharePoint share), download the
    archive by hand, upload it (e.g. as a private Kaggle dataset) and pass ``local_zip``:
    either the zip file itself or the folder Kaggle extracted it into.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / ".extracted"
    if marker.exists():
        return dest

    if local_zip is not None and Path(local_zip).is_dir():
        # Kaggle auto-extracts uploaded zips into a read-only folder: copy it, then open nested zips.
        shutil.copytree(local_zip, dest / "raw", dirs_exist_ok=True)
        for inner in sorted((dest / "raw").rglob("*.zip")):
            target = inner.with_suffix("")
            if not target.exists():
                with zipfile.ZipFile(inner) as zf:
                    zf.extractall(target)
        marker.touch()
        return dest
    if local_zip is not None:
        archive = Path(local_zip)
    else:
        import requests

        archive = dest / "CCEDD.zip"
        if not archive.exists():
            print(f"Downloading CCEDD to {archive} ...")
            with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
                r.raise_for_status()
                ctype = r.headers.get("content-type", "")
                if "html" in ctype:
                    raise RuntimeError(
                        "SharePoint returned a web page instead of the archive. Download CCEDD "
                        "manually from https://github.com/nachifur/LLPC and pass local_zip=..."
                    )
                with open(archive, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)

    _extract_recursive(archive, dest / "raw")
    marker.touch()
    return dest


def _extract_recursive(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)
    # CCEDD nests png.zip / json.zip inside the main archive.
    for inner in sorted(out_dir.rglob("*.zip")):
        target = inner.with_suffix("")
        if not target.exists():
            with zipfile.ZipFile(inner) as zf:
                zf.extractall(target)


def find_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    """Return sorted (image, json) pairs found anywhere under ``root``, matched by file stem."""
    root = Path(root)
    images = {p.stem: p for p in root.rglob("*.png") if "edge" not in p.parts}
    jsons = {p.stem: p for p in root.rglob("*.json")}
    stems = sorted(set(images) & set(jsons))
    return [(images[s], jsons[s]) for s in stems]


# ----------------------------------------------------------------------------- parsing
@dataclass
class Annotation:
    image_path: Path
    width: int
    height: int
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # x1,y1,x2,y2 (pixels)
    labels: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=int))  # index in ALL_CLASSES
    polygons: list = field(default_factory=list)
    raw_labels: list = field(default_factory=list)


def _class_from_text(text: str) -> int | None:
    t = (text or "").lower()
    if any(w in t for w in _NUCLEUS_WORDS):
        return 1
    if any(w in t for w in _CELL_WORDS):
        return 0
    return None


def _polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _assign_by_geometry(polys: list[np.ndarray]) -> list[int]:
    """Nucleus = an outline whose centroid lies inside a clearly larger outline."""
    import cv2

    areas = [_polygon_area(p) for p in polys]
    out = []
    for i, p in enumerate(polys):
        c = tuple(map(float, p.mean(axis=0)))
        is_nuc = False
        for j, q in enumerate(polys):
            if i == j or areas[j] < 2.0 * areas[i]:
                continue
            if cv2.pointPolygonTest(q.astype(np.float32).reshape(-1, 1, 2), c, False) >= 0:
                is_nuc = True
                break
        out.append(1 if is_nuc else 0)
    return out


def parse_labelme(image_path: Path, json_path: Path, keep_nuclei: bool = False) -> Annotation:
    """Read one LabelMe file. Only cell outlines are kept unless ``keep_nuclei`` is True."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    H, W = int(data["imageHeight"]), int(data["imageWidth"])
    polys, texts = [], []
    for s in data.get("shapes", []):
        pts = np.asarray(s.get("points", []), dtype=float)
        if pts.ndim != 2 or len(pts) < 3:
            continue
        pts[:, 0] = pts[:, 0].clip(0, W - 1)
        pts[:, 1] = pts[:, 1].clip(0, H - 1)
        polys.append(pts)
        texts.append(str(s.get("label", "")))

    from_text = [_class_from_text(t) for t in texts]
    if polys and any(c is None for c in from_text):
        geo = _assign_by_geometry(polys)
        labels = [c if c is not None else g for c, g in zip(from_text, geo)]
    else:
        labels = from_text

    boxes = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in polys]).reshape(-1, 4)
    keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
    if not keep_nuclei:
        keep &= np.asarray(labels, dtype=int).reshape(-1) == 0
    return Annotation(
        image_path=image_path, width=W, height=H,
        boxes=boxes[keep], labels=np.asarray(labels, dtype=int)[keep],
        polygons=[p for p, k in zip(polys, keep) if k], raw_labels=[t for t, k in zip(texts, keep) if k],
    )


# ------------------------------------------------------------------------------- split
def ccedd_split(n: int, ratio=(6, 1, 3), seed: int = 10) -> dict[str, list[int]]:
    """Reproduce the train/val/test split of the LLPC code (flist_train_val_test.py).

    The original sorts file names, shuffles indices with ``random.seed(10)`` and cuts
    them 6:1:3 using floor, with the remainder going to the test set.
    """
    rng_state = random.getstate()
    random.seed(seed)
    ids = list(range(n))
    random.shuffle(ids)
    random.setstate(rng_state)
    n_train = int(np.floor(ratio[0] * n / 10))
    n_val = int(np.floor(ratio[1] * n / 10))
    return {"train": ids[:n_train], "val": ids[n_train:n_train + n_val], "test": ids[n_train + n_val:]}


# ------------------------------------------------------------------------------ export
def _resize_scale(w: int, h: int, max_side: int | None) -> float:
    return 1.0 if not max_side else min(1.0, max_side / max(w, h))


def export_yolo(anns: list[Annotation], split: dict[str, list[int]], out: str | Path,
                max_side: int | None = 1024, transform=None) -> Path:
    """Write an Ultralytics YOLO dataset (images/, labels/, data.yaml).

    ``transform`` is an optional ``f(rgb_uint8) -> rgb_uint8`` used to create a
    preprocessed copy of the dataset (for the raw-vs-preprocessed ablation).
    """
    import cv2

    out = Path(out)
    for name, idx in split.items():
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / name).mkdir(parents=True, exist_ok=True)
        for i in idx:
            a = anns[i]
            img = cv2.cvtColor(cv2.imread(str(a.image_path)), cv2.COLOR_BGR2RGB)
            s = _resize_scale(a.width, a.height, max_side)
            if s != 1.0:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if transform is not None:
                img = transform(img)
            stem = a.image_path.stem
            cv2.imwrite(str(out / "images" / name / f"{stem}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            lines = []
            for (x1, y1, x2, y2), c in zip(a.boxes, a.labels):
                cx, cy = (x1 + x2) / 2 / a.width, (y1 + y2) / 2 / a.height
                bw, bh = (x2 - x1) / a.width, (y2 - y1) / a.height
                lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (out / "labels" / name / f"{stem}.txt").write_text("\n".join(lines))
    yaml = [f"path: {out.resolve()}", "train: images/train", "val: images/val", "test: images/test",
            f"nc: {len(CLASSES)}", f"names: {CLASSES}"]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    return out / "data.yaml"


def export_coco(anns: list[Annotation], split: dict[str, list[int]], out: str | Path,
                max_side: int | None = 1024) -> dict[str, Path]:
    """Write COCO json files (one per split) that point at the YOLO image folders.

    Box coordinates are scaled the same way as the exported images.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, idx in split.items():
        images, annotations = [], []
        aid = 1
        for img_id, i in enumerate(idx, start=1):
            a = anns[i]
            s = _resize_scale(a.width, a.height, max_side)
            images.append({"id": img_id, "file_name": f"{a.image_path.stem}.png",
                           "width": int(round(a.width * s)), "height": int(round(a.height * s))})
            for (x1, y1, x2, y2), c in zip(a.boxes * s, a.labels):
                annotations.append({"id": aid, "image_id": img_id, "category_id": int(c) + 1,
                                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                    "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0})
                aid += 1
        coco = {"images": images, "annotations": annotations,
                "categories": [{"id": k + 1, "name": n} for k, n in enumerate(CLASSES)]}
        p = out / f"{name}.json"
        p.write_text(json.dumps(coco))
        paths[name] = p
    return paths


def dataset_stats(anns: list[Annotation]):
    import pandas as pd

    rows = []
    for a in anns:
        for (x1, y1, x2, y2), c in zip(a.boxes, a.labels):
            rows.append({"image": a.image_path.stem, "class": ALL_CLASSES[c], "w": x2 - x1, "h": y2 - y1,
                         "area": (x2 - x1) * (y2 - y1)})
    return pd.DataFrame(rows)


def ensure_dataset(data_dir: str | Path, local_zip: str | Path | None = None,
                   variants=("raw", "clahe", "bilateral+clahe", "hematoxylin"), max_side: int = 1024,
                   seed: int = 10) -> Path:
    """Make sure the YOLO/COCO exports from notebook 01 exist (recreate them if not).

    Lets notebooks 02-04 run in a fresh Kaggle session without rerunning notebook 01 by hand.
    """
    from . import preprocess as pp

    data_dir = Path(data_dir)
    missing = [v for v in variants if not (data_dir / "yolo" / v / "data.yaml").exists()]
    if not missing:
        return data_dir
    download_ccedd(data_dir, local_zip=local_zip)
    pairs = find_pairs(data_dir / "raw")
    anns = [parse_labelme(i, j) for i, j in pairs]
    split = ccedd_split(len(anns), seed=seed)
    for v in missing:
        out = data_dir / "yolo" / v
        print(f"exporting {v} ...")
        export_yolo(anns, split, out, max_side=max_side, transform=pp.PIPELINES[v])
        export_coco(anns, split, out / "coco", max_side=max_side)
    return data_dir
