# Depth-Assisted Image Classification

RGB vs. RGB + pseudo-depth classification experiments built on top of
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). This is a
Semester 7 minor project with two evaluation tracks:

1. **Washington RGB-D benchmark** — frozen Depth Anything V2 pseudo-depth plus a
   dual ResNet-18 network, with seven fusion variants (E1–E7) evaluated over
   instance-disjoint trial splits.
2. **Camera-domain demo** — a six-class camera/object classifier (stapler, pen,
   water bottle, computer mouse, scissors, mobile phone) that compares an
   RGB-only model against one that also sees pseudo-depth.

Depth maps are **model predictions, not ground truth**. Hyper-parameters and
model selection use only train/validation splits; the held-out test set is never
used for tuning, and negative results are reported as such.

---

## Repository layout

| Path | Purpose |
| --- | --- |
| `app.py` | Original Depth Anything V2 Gradio demo (depth prediction only). |
| `depth_anything_v2/` | Depth Anything V2 model code (upstream). |
| `Depth_Assisted_Local_RTX3050.py` | Main benchmark runner: download, pseudo-depth, train E1–E7, eval, robustness and alpha analysis. Tuned for a 6 GB RTX 3050 laptop GPU. |
| `camera_demo.py` | Six-class camera dataset pipeline: download/crop, pseudo-depth, ResNet-18 training and paired RGB / RGB+D evaluation. |
| `camera_robust.py` | Frozen-CLIP linear-probe variant of the camera classifier, with YOLO-World localization and one-image prediction. |
| `run-local/` | Generated datasets, splits, metrics, figures and checkpoints (bulk data is git-ignored). |
| `camera_rgb_only.joblib` | Final CLIP linear probe trained on RGB features. |
| `camera_rgb_depth.joblib` | Final CLIP linear probe trained on RGB + depth features. |
| `camera_model.json` | Metadata for the two probes above. |
| `yolov8x-worldv2.pt` | YOLO-World localizer used by `camera_robust.py`. |

## Requirements

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# CUDA build for the RTX 3050 (example; pick the wheel matching your driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

`requirements.txt` covers the benchmark and camera pipelines. The demo and CLIP
probe additionally need:

```powershell
pip install gradio ultralytics
pip install git+https://github.com/openai/CLIP.git
```

## Models

Model weights are stored with **Git LFS** (see `.gitattributes`). Install LFS and
pull the files after cloning:

```powershell
git lfs install
git lfs pull
```

| Model file | Role | Approx. size |
| --- | --- | --- |
| `yolov8x-worldv2.pt` | Open-vocabulary localizer for `camera_robust.py` | 140 MB |
| `run-local/_models/depth_anything_v2_vits.pth` | Depth Anything V2 Small checkpoint | 95 MB |
| `camera_rgb_only.joblib` | Portable RGB-only camera classifier | < 1 MB |
| `camera_rgb_depth.joblib` | Portable RGB + depth camera classifier | < 1 MB |
| `run-local/camera-robust-80/models/*.joblib` | Probes from the 80-image-per-class run | < 1 MB |
| `run-local/camera_calibration.pt` | Per-class calibration parameters | < 1 MB |

The Depth Anything V2 checkpoint is downloaded automatically from the Hugging
Face Hub when missing. The large training checkpoints under
`run-local/checkpoints/` (E1–E7 × 3 seeds) are **not** committed — they are
regenerable artifacts, and the full set is over 6 GB.

## Usage

### Depth Anything V2 demo

```powershell
python app.py
```

The demo downloads the ViT-L checkpoint from the Hugging Face Hub on first run.

### Washington RGB-D benchmark

Run everything (download → pseudo-depth → train E1–E7 → evaluate):

```powershell
python .\Depth_Assisted_Local_RTX3050.py --stage all
```

Common variants:

```powershell
python .\Depth_Assisted_Local_RTX3050.py --stage depth --depth-max 200
python .\Depth_Assisted_Local_RTX3050.py --stage robust --full   # degraded-RGB robustness
python .\Depth_Assisted_Local_RTX3050.py --stage alpha --full    # alpha vs. depth quality
python .\Depth_Assisted_Local_RTX3050.py --stage all --final     # full report run, 3 seeds
```

Interrupting a run is safe: re-running the same command resumes from `last.pt`
and existing outputs.

Outputs land in `run-local/metrics/`, `run-local/samples/`, and
`run-local/checkpoints/`.

### Camera-domain ResNet-18 demo

```powershell
python camera_demo.py probe    --root run-local/camera-demo
python camera_demo.py download --root run-local/camera-demo --max-per-class 120
python camera_demo.py depth    --root run-local/camera-demo
python camera_demo.py train    --root run-local/camera-demo --epochs 12
python camera_demo.py evaluate --root run-local/camera-demo
python camera_demo.py predict  --image path\to\photo.jpg --top-k 5
```

Verification helpers: `verify-data`, `verify-checkpoints`, `verify-results`.

### Camera-domain CLIP probes

```powershell
python camera_robust.py prepare  --root run-local/camera-robust-80
python camera_robust.py localize --root run-local/camera-robust-80
python camera_robust.py depth    --root run-local/camera-robust-80
python camera_robust.py embed    --root run-local/camera-robust-80
python camera_robust.py fit      --root run-local/camera-robust-80
python camera_robust.py predict  --root run-local/camera-robust-80 --image path\to\photo.jpg
```

`verify-models` checks that the YOLO, Depth Anything V2 and joblib artifacts are
present before inference.

## Experimental variants

| ID | Model |
| --- | --- |
| E1 | RGB only (ResNet-18) |
| E2 | Pseudo-depth only |
| E3 | Early concatenation of RGB + depth |
| E4 | Scalar gated fusion |
| E5 | Channel-wise gated fusion |
| E6 | Sensor-style concatenation |
| E7 | Sensor-style gated fusion |

The camera pipeline compares its own RGB-only and RGB+depth models on the same
held-out images.

## Notes and credits

- Depth Anything V2: Yang et al., *Depth Anything V2*, 2024
  ([paper](https://arxiv.org/abs/2406.09414),
  [project page](https://depth-anything-v2.github.io)).
- Washington RGB-D object dataset: University of Washington.
- Camera images are derived from Open Images and Wikimedia Commons.
- Upstream Depth Anything V2 code and demo are licensed under Apache-2.0.
