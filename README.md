# Depth-Assisted Image Classification

A Semester 7 minor project built on top of
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). The study
asks whether **frozen pseudo-depth** from Depth Anything V2 improves object
classification on the **Washington RGB-D** benchmark, using a dual ResNet-18
network and seven fusion variants (E1–E7) evaluated over instance-disjoint trial
splits.

Depth maps are **model predictions, not ground truth**. Hyper-parameters and model
selection use only the train/validation splits; the held-out test set is never used
for tuning, and negative results are reported as such.

---

## Repository layout

| Path | Purpose |
| --- | --- |
| `app.py` | Depth Anything V2 Gradio demo (monocular depth prediction only). |
| `depth_anything_v2/` | Depth Anything V2 model code (DINOv2 backbone + DPT head). |
| `Depth_Assisted_Local_RTX3050.py` | Main benchmark runner: dataset download, pseudo-depth generation, E1–E7 training, evaluation, robustness and alpha analysis. Tuned for a 6 GB RTX 3050 laptop GPU. |
| `run-local/` | Splits, metrics, figures, depth maps and checkpoints. Bulk data is git-ignored; small report artifacts are tracked. |

## Requirements

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# CUDA build for the RTX 3050 (example; pick the wheel matching your driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

`requirements.txt` covers both the Gradio demo and the benchmark runner.

## Models

The Depth Anything V2 Small checkpoint is stored with **Git LFS** (see
`.gitattributes`). Install LFS and pull the files after cloning:

```powershell
git lfs install
git lfs pull
```

| Model file | Role | Approx. size |
| --- | --- | --- |
| `run-local/_models/depth_anything_v2_vits.pth` | Depth Anything V2 Small checkpoint used for pseudo-depth | 95 MB |

If the checkpoint is missing, the benchmark downloads it automatically from the
Hugging Face Hub. The demo in `app.py` likewise downloads its ViT-L checkpoint on
first run.

Training checkpoints under `run-local/checkpoints/` (E1–E7 × 3 seeds) are **not**
committed — they are regenerable artifacts and the full set is over 6 GB.

## Usage

### Depth Anything V2 demo

```powershell
python app.py
```

Upload an image to get a colored depth map plus grayscale and 16-bit raw depth
downloads. The ViT-L checkpoint is fetched from the Hugging Face Hub on first run.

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

Outputs land in `run-local/metrics/`, `run-local/samples/`,
`run-local/splits/` and `run-local/checkpoints/`.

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

## Notes and credits

- Depth Anything V2: Yang et al., *Depth Anything V2*, 2024
  ([paper](https://arxiv.org/abs/2406.09414),
  [project page](https://depth-anything-v2.github.io)).
- Washington RGB-D object dataset: University of Washington.
- Upstream Depth Anything V2 code and demo are licensed under Apache-2.0.
