# Region of interest detection in Pap smear images (CCEDD)

Semester project for an image analysis course. It compares **classical image processing** with
**deep learning detectors** for finding cells (bounding boxes) in Pap smear images, on the
[CCEDD](https://github.com/nachifur/LLPC) dataset (Liu et al., *Front. Neuroinform.* 2022).

## Plan

| Step | Notebook | Status |
|---|---|---|
| 1. Data: download CCEDD, cell outlines to boxes, authors' 6:1:3 split, classical preprocessing and its measured effect, YOLO/COCO export | `notebooks/01_data_preparation.ipynb` | done |
| 2. Classical cell detector (colour/grey foreground, morphology, seeded watershed), scored with COCO AP | `notebooks/02_classical_baseline.ipynb` | done |
| 3. Deep detectors on Kaggle GPU: Faster R-CNN, YOLO11, RT-DETR, each on raw and preprocessed images | `notebooks/03_deep_detectors.ipynb` | written, run on Kaggle GPU |
| 4. Comparison with the literature, LaTeX paper | `notebooks/04_comparison.ipynb`, `paper/` | written; tables and numbers filled after the Kaggle runs |

## Layout

```
src/ccedd.py        download, LabelMe parsing, boxes, split, YOLO/COCO export
src/preprocess.py   classical preprocessing pipelines and quality measures
src/classical.py    learning-free cell detector (foreground threshold, morphology, seeded watershed)
src/evaluate.py     COCO mAP and P/R/F1 shared by all methods
src/faster_rcnn.py  torchvision Faster R-CNN training and inference
notebooks/          the project notebooks, run in order
paper/              LaTeX report (IEEEtran); notebook 04 writes paper/tables and paper/figures
results/            CSV tables and figures written by the notebooks
```

## Running

Locally: `pip install -r requirements.txt`, then open the notebooks.

On Kaggle: create a notebook, switch **Internet on**, and upload or copy the notebook. The first cell
clones this repository if `src/` is not found (the repository must be public for that, otherwise
upload `src/` as a Kaggle dataset and add it to `sys.path`).

**Dataset download.** The notebook tries the authors' SharePoint link automatically. If that fails,
download CCEDD by hand from the [LLPC repository](https://github.com/nachifur/LLPC), upload the zip as
a **private** Kaggle dataset, and set `CCEDD_ZIP=/kaggle/input/<name>/<file>.zip` (or edit `LOCAL_ZIP`).
The CCEDD terms of use allow non-commercial research and education use only, and forbid
redistributing the images, so `data/` is git-ignored.

## Order of work on Kaggle

1. `01_data_preparation` (CPU is enough), 2. `02_classical_baseline` (CPU), 3. `03_deep_detectors` (GPU; can be split
over several sessions, finished runs are skipped), 4. `04_comparison` (CPU). Download `results/` at the end, put it in
this repository's `results/` folder, then run 04 locally or on Kaggle to regenerate `paper/tables` and `paper/figures`.
Compile the paper with `latexmk -pdf main.tex` in `paper/` or upload the folder to Overleaf.
