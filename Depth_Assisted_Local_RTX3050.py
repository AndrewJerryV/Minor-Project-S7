#!/usr/bin/env python3
r"""Depth-Assisted Image Classification — local RTX 3050 6GB runner (Windows-safe).

Ported from Depth_Assisted_Kaggle.ipynb (which was ported from
Depth_Assisted_Colab.ipynb). Same PDF protocol (Steps 1-7, E1-E7, Sec 8-9):
Washington RGB-D eval set, instance-disjoint trial splits, frozen
Depth Anything V2 offline pseudo-depth, dual ResNet-18 gated fusion.

PDF Sec 13 traceability: pseudo-depth from Depth Anything V2 is a model
prediction, NOT ground-truth depth. The learned gate is reported as an
adaptive depth-contribution (fusion) weight unless Sec 9 analysis shows a
positive alpha-vs-quality relationship. No model/hyperparameter selection
uses the test set (tuning on train/val only); negative results are reported.

Local adaptations for RTX 3050 6GB Laptop GPU:
  * Single GPU, no DataParallel, no Drive/Kaggle paths (all under ./run-local/).
  * DEPTH_MODEL default "small" (fast smoke); "large" supported overnight with
    input-size cap (336) + fp16 + per-image OOM fallback to 280px.
  * Training BATCH=20 + --accum 4 (effective 80) + AMP; NUM_WORKERS=0 default
    (Windows-safe; override with care).
  * Ctrl+C = pause; re-run the same command to resume (skip-if-exists +
    last.pt/best.pt resume everywhere).

Covers the ENTIRE eval set: all_rgb = train+val+test of the chosen trial
(all 300 instances / 51 categories for trial N). Other trials/seeds via flags.

Usage (PowerShell, from this folder):
  python .\Depth_Assisted_Local_RTX3050.py --stage all
  python .\Depth_Assisted_Local_RTX3050.py --stage depth --depth-max 200   # smoke: 200 imgs
  python .\Depth_Assisted_Local_RTX3050.py --stage all --depth-model large # overnight ViT-L
  python .\Depth_Assisted_Local_RTX3050.py --stage train --full            # all E1-E7
  python .\Depth_Assisted_Local_RTX3050.py --stage eval --full
  python .\Depth_Assisted_Local_RTX3050.py --stage all --final             # REPORT run:
        # = --full --seeds 0,1,2 --quality-n 1500 + all stages incl. alpha/robust
  python .\Depth_Assisted_Local_RTX3050.py --stage robust --full            # RQ4 degraded-RGB
  python .\Depth_Assisted_Local_RTX3050.py --stage alpha --full            # RQ5 alpha-vs-quality
"""

import argparse
import json
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe on Windows (no display needed)

from torch.utils.data import Dataset  # module level: FusionDataset must be picklable for spawn workers

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_BASE = "http://rgbd-dataset.cs.washington.edu/dataset/rgbd-dataset_eval"
FILES = ["rgbd-dataset_eval.zip", "testinstance_ids.txt", "README.txt"]

MODEL_SPECS = {
    "small": dict(encoder="vits", features=64, out_channels=[48, 96, 192, 384],
                  repo="depth-anything/Depth-Anything-V2-Small",
                  file="depth_anything_v2_vits.pth"),
    "base": dict(encoder="vitb", features=128, out_channels=[96, 192, 384, 768],
                 repo="depth-anything/Depth-Anything-V2-Base",
                 file="depth_anything_v2_vitb.pth"),
    "large": dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024],
                  repo="depth-anything/Depth-Anything-V2-Large",
                  file="depth_anything_v2_vitl.pth"),
}

PAT = re.compile(r"^(.+?)_(\d+)_(\d+)_(\d+)_crop\.png$")  # category may contain underscores


# ---------------------------------------------------------------- paths
class Ctx:
    def __init__(self, a):
        self.a = a
        self.root = Path(a.root).resolve()
        self.dl_dir = self.root / "_downloads"
        self.data_parent = self.root / "data"
        self.data_dir = self.data_parent / "rgbd-dataset_eval"
        self.split_dir = self.root / "splits"
        self.ckpt_dir = self.root / "checkpoints"
        self.metric_dir = self.root / "metrics"
        self.model_cache = self.root / "_models"
        self.manifest = self.root / "manifest.csv"
        self.pseudo_dir = self.root / (
            "pseudo-depth-vits" if a.depth_model == "small"
            else "pseudo-depth-vitb" if a.depth_model == "base"
            else "pseudo-depth-vitl")
        for d in [self.root, self.dl_dir, self.data_parent, self.split_dir,
                  self.ckpt_dir, self.metric_dir, self.model_cache]:
            d.mkdir(parents=True, exist_ok=True)
        self.seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]


def pseudo_path_for(ctx, rgb):
    rgb = Path(rgb)
    try:
        rel = rgb.relative_to(ctx.data_dir)
    except Exception:
        rel = Path(rgb.parent.name) / rgb.name
    return ctx.pseudo_dir / rel.parent / (rgb.stem + "_pseudo.png")


# ---------------------------------------------------------------- env
def check_env(ctx):
    import torch
    print(f"[env] python {sys.version.split()[0]} | torch {torch.__version__}")
    assert torch.cuda.is_available(), (
        "CUDA not available — install a CUDA torch build first "
        "(torch.cuda.is_available() must be True for this runner).")
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[env] gpu0: {name} | total {total:.1f} GB | count {torch.cuda.device_count()}")
    if ctx.a.depth_model == "large" and total < 6.5:
        print("[env] WARNING: <6.5GB total with ViT-L — fp16@336 + OOM fallback engaged. "
              "Close browsers/overlays while depth runs.")
    import torch.backends.cudnn as cudnn
    cudnn.benchmark = True
    return "cuda"


# ---------------------------------------------------------------- Sec 1a download
def download_with_resume(url, out, tries=5, timeout=60):
    out = Path(out)
    done = out.with_suffix(out.suffix + ".done")
    if done.exists() and out.exists() and out.stat().st_size > 0:
        print(f"  skip (done): {out.name}")
        return out
    start = out.stat().st_size if out.exists() else 0
    mode = "fresh" if start == 0 else f"resume @ {start/1e6:.1f}MB"
    print(f"  downloading: {url} -> {out} ({mode})")
    for t in range(1, tries + 1):
        try:
            req = urllib.request.Request(url)
            if start > 0:
                req.add_header("Range", f"bytes={start}-")
            with urllib.request.urlopen(req, timeout=timeout) as r, open(out, "ab") as f:
                shutil.copyfileobj(r, f, length=1024 * 256)
            if out.stat().st_size == 0:
                raise IOError("empty file after download")
            done.touch()
            print(f"    saved {out.stat().st_size/1e6:.1f} MB")
            return out
        except Exception as e:
            print(f"    attempt {t}/{tries} failed: {e}")
            start = out.stat().st_size if out.exists() else 0
            time.sleep(3)
    raise IOError(f"download failed after {tries} tries: {url}")


def stage_download(ctx):
    print("[1a] dataset staging (UW server, one-time; resume-safe)")
    for f in FILES:
        download_with_resume(f"{EVAL_BASE}/{f}", ctx.dl_dir / f)
    # unzip once to local NVMe/disk (Windows-safe: pure zipfile, no shell unzip)
    zip_p = ctx.dl_dir / "rgbd-dataset_eval.zip"
    mark = ctx.data_parent / ".unzip.done"
    if mark.exists() and ctx.data_dir.exists() and any(ctx.data_dir.iterdir()):
        print("  unzip skipped (marker present).")
    else:
        print("  unzipping (one-time, a few minutes)...")
        ctx.data_parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_p) as z:
            z.extractall(ctx.data_parent)
        inner = ctx.data_parent / "rgbd-dataset_eval" / "rgbd-dataset_eval"
        if inner.is_dir():  # flatten double-nested layout if present
            print("  flattening double-nested dir...")
            for x in inner.iterdir():
                shutil.move(str(x), str(ctx.data_parent / "rgbd-dataset_eval" / x.name))
            inner.rmdir()
        mark.touch()
        print("  unzipped.")
    names = sorted(p.name for p in ctx.data_dir.iterdir())
    print(f"  DATA_DIR: {len(names)} entries, e.g. {names[:5]}")


# ---------------------------------------------------------------- Sec 1b manifest
def find_rgb_files(root):
    files = sorted(root.rglob("*_crop.png"))
    return [f for f in files
            if not f.name.endswith("_depthcrop.png") and not f.name.endswith("_maskcrop.png")]


def stage_manifest(ctx):
    import pandas as pd
    print("[1b] manifest (RGB + sensor-depth + mask triplets, PDF Step 1)")
    if ctx.manifest.exists():
        import pandas as pd2
        df = pd2.read_csv(ctx.manifest)
        print(f"  loaded manifest: {len(df)} rows")
        return
    rgb_files = find_rgb_files(ctx.data_dir)
    print(f"  found {len(rgb_files)} RGB crops")
    rows, missing_depth = [], 0
    for rgb in rgb_files:
        m = PAT.match(rgb.name)
        if not m:
            continue
        cat, num, vid, frm = m.group(1), m.group(2), m.group(3), m.group(4)
        inst = f"{cat}_{num}"
        stem = f"{cat}_{num}_{vid}_{frm}"
        depth = rgb.parent / f"{stem}_depthcrop.png"
        mask = rgb.parent / f"{stem}_maskcrop.png"
        if not depth.exists():
            missing_depth += 1
            continue
        rows.append(dict(rgb=str(rgb), sensor_depth=str(depth),
                         mask=str(mask) if mask.exists() else "",
                         category=cat, instance=inst, video=int(vid), frame=int(frm)))
    df = pd.DataFrame(rows)
    df.to_csv(ctx.manifest, index=False)
    print(f"  saved: {len(df)} rows, missing-depth skipped: {missing_depth}")
    print(f"  categories: {df.category.nunique()}, instances: {df.instance.nunique()}")


# ---------------------------------------------------------------- Sec 1c splits
def inst_cat(inst):
    return re.sub(r"_\d+$", "", inst)


def stage_splits(ctx):
    import pandas as pd
    print(f"[1c] official instance-disjoint splits, trial {ctx.a.trial} (PDF Sec 3)")
    df = pd.read_csv(ctx.manifest)
    split_ids = ctx.dl_dir / "testinstance_ids.txt"
    assert split_ids.exists(), "testinstance_ids.txt missing — run --stage download first"
    trials, cur = {}, None
    for line in split_ids.read_text().splitlines():
        line = line.strip()
        if line.startswith("******"):
            cur = int("".join(c for c in line if c.isdigit()))
            trials[cur] = []
        elif line and cur is not None:
            trials[cur].append(line)
    assert ctx.a.trial in trials, f"trial {ctx.a.trial} not in file (have {sorted(trials)})"
    test_insts = set(trials[ctx.a.trial])
    print(f"  trial {ctx.a.trial}: {len(test_insts)} test instances (expect ~51)")
    cats = sorted(df.category.unique())
    label_map = {c: i for i, c in enumerate(cats)}
    (ctx.split_dir / "label_map.json").write_text(json.dumps(label_map, indent=1))
    print(f"  C = {len(cats)} categories")
    by_cat = defaultdict(list)
    for inst in sorted(df.instance.unique()):
        by_cat[inst_cat(inst)].append(inst)
    val_insts, train_insts = set(), set()
    for cat, insts in by_cat.items():
        rest = [i for i in insts if i not in test_insts]
        assert len(rest) >= 2, f"category {cat} has <2 non-test instances — cannot make val"
        val_insts.add(rest[0])
        train_insts.update(rest[1:])

    def dump(subset, name):
        sub = df[df.instance.isin(subset)].copy()
        sub["label"] = sub.category.map(label_map)
        out = ctx.split_dir / f"trial{ctx.a.trial}_{name}.txt"
        sub[["rgb", "sensor_depth", "mask", "label", "category", "instance"]].to_csv(out, index=False)
        return sub
    tr, va, te = dump(train_insts, "train"), dump(val_insts, "val"), dump(test_insts, "test")
    assert set(tr.instance) & set(te.instance) == set(), "LEAK: train/test share instances!"
    assert set(va.instance) & set(te.instance) == set(), "LEAK: val/test share instances!"
    assert set(tr.instance) & set(va.instance) == set(), "LEAK: train/val share instances!"
    print(f"  train: {len(tr)}/{tr.instance.nunique()} | val: {len(va)}/{va.instance.nunique()} "
          f"| test: {len(te)}/{te.instance.nunique()} — leakage check PASSED")


# ---------------------------------------------------------------- models (Sec 3-6, PDF Steps 3-6)
def build_models():
    import torch
    import torch.nn as nn
    import torchvision.models as M

    class ResNet18Trunk(nn.Module):
        def __init__(self, pretrained=True):
            super().__init__()
            try:
                base = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            except Exception:
                base = M.resnet18(pretrained=pretrained)
            self.stem = nn.Sequential(*list(base.children())[:-1])
        def forward(self, x):
            return self.stem(x).flatten(1)

    class ScalarGate(nn.Module):
        def __init__(self, d=1024, h=128):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 1))
        def forward(self, fr, fd):
            a = torch.sigmoid(self.mlp(torch.cat([fr, fd], dim=1)))
            return fr + a * fd, a.squeeze(1)

    class ChannelGate(nn.Module):
        def __init__(self, d=1024, h=128, c=512):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, c))
        def forward(self, fr, fd):
            a = torch.sigmoid(self.mlp(torch.cat([fr, fd], dim=1)))
            return fr + a * fd, a

    class GatedClassifier(nn.Module):
        def __init__(self, nclass, mode="scalar", use_depth=True):
            super().__init__()
            self.rgb = ResNet18Trunk(True)
            self.use_depth = use_depth
            self.mode = mode
            if use_depth:
                self.dep = ResNet18Trunk(True)
                self.gate = ScalarGate() if mode == "scalar" else ChannelGate() if mode == "channel" else None
                fc_in = 1024 if mode == "concat" else 512
            else:
                fc_in = 512
            self.fc = nn.Linear(fc_in, nclass)
        def forward(self, xr, xd=None):
            fr = self.rgb(xr)
            if not self.use_depth:
                return self.fc(fr), None
            fd = self.dep(xd)
            if self.mode == "concat":
                return self.fc(torch.cat([fr, fd], dim=1)), None
            ff, a = self.gate(fr, fd)
            return self.fc(ff), a

    return ResNet18Trunk, GatedClassifier


# E1-E7 per PDF Sec 7. Mapping note: PDF E7 = "RGB + sensor depth, same fusion
# strategy". E6 mirrors E3 (concat baseline) on sensor depth; E7 mirrors E5
# (channel-gate, the proposed fine-grained variant) on sensor depth, so that
# E4/E5 vs E6/E7 answers RQ3 (pseudo vs sensor benefit) for the gated family.
EXPS = {
    "E1_rgb-only":      dict(use_depth=False, mode="scalar", depth_source="none"),
    "E2_pseudo-only":    dict(use_depth="depthonly", mode="scalar", depth_source="pseudo"),
    "E3_concat":        dict(use_depth=True, mode="concat", depth_source="pseudo"),
    "E4_scalar-gate":   dict(use_depth=True, mode="scalar", depth_source="pseudo"),
    "E5_channel-gate":  dict(use_depth=True, mode="channel", depth_source="pseudo"),
    "E6_sensor-concat": dict(use_depth=True, mode="concat", depth_source="sensor"),
    "E7_sensor-gate":   dict(use_depth=True, mode="channel", depth_source="sensor"),
}
FAST_EXPS = ["E1_rgb-only", "E3_concat", "E5_channel-gate"]


# ---------------------------------------------------------------- Sec 1d smoke
def stage_smoke(ctx):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
    import matplotlib.pyplot as plt
    print("[1d] RGB pipeline smoke (PDF Step 1)")
    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    from PIL import Image
    train_tf = T.Compose([T.Resize((ctx.a.img_size, ctx.a.img_size)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.2, 0.2, 0.2, 0.05), T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.Resize((ctx.a.img_size, ctx.a.img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])

    class RGBDClassification(Dataset):
        def __init__(self, csv_path, tf):
            self.rows = pd.read_csv(csv_path).reset_index(drop=True)
            self.tf = tf
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            r = self.rows.iloc[i]
            x = self.tf(Image.open(r["rgb"]).convert("RGB"))
            return x, int(r["label"]), str(r["rgb"])

    for split, tf in [("train", train_tf), ("val", eval_tf), ("test", eval_tf)]:
        ds = RGBDClassification(ctx.split_dir / f"trial{ctx.a.trial}_{split}.txt", tf)
        dl = DataLoader(ds, batch_size=8, shuffle=(split == "train"), num_workers=0)
        xb, yb, _ = next(iter(dl))
        print(f"  {split}: N={len(ds)} batch {tuple(xb.shape)} labels {yb[:4].tolist()}")
    ds0 = RGBDClassification(ctx.split_dir / f"trial{ctx.a.trial}_train.txt", eval_tf)
    fig, ax = plt.subplots(2, 5, figsize=(12, 5))
    for k in range(10):
        x, y, _p = ds0[k * max(1, len(ds0) // 10)]
        img = x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)
        ax.flat[k].imshow(np.clip(img, 0, 1))
        ax.flat[k].set_title(f"y={y}", fontsize=9)
        ax.flat[k].axis("off")
    plt.suptitle("Train samples (deterministic view)")
    plt.tight_layout()
    out = ctx.metric_dir / "rgb_montage.png"
    plt.savefig(str(out), dpi=120)
    plt.close()
    print(f"  montage -> {out}")
    tr = pd.read_csv(ctx.split_dir / f"trial{ctx.a.trial}_train.txt")
    print(f"  train images per class: min {tr.label.value_counts().min()} "
          f"max {tr.label.value_counts().max()} (macro-F1 is primary, PDF Sec 8)")


# ---------------------------------------------------------------- Sec 2 depth (single GPU, fp16, OOM fallback)
def run_depth_for_list(model, rgb_list, ctx, desc, input_size, use_fp16, device):
    import cv2
    import numpy as np
    import torch
    from tqdm import tqdm
    n_ok, n_skip, n_oom_fallback = 0, 0, 0
    autocast = (torch.autocast("cuda", dtype=torch.float16)
                if (use_fp16 and device == "cuda") else None)
    from contextlib import nullcontext
    with torch.no_grad():
        for rgb in tqdm(rgb_list, desc=desc):
            out = pseudo_path_for(ctx, rgb)
            if out.exists():
                n_skip += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                bgr = cv2.imread(rgb)
                if bgr is None:
                    print(f"  unreadable: {rgb}")
                    continue
                h, w = bgr.shape[:2]
                s = input_size / max(h, w)
                if s < 1.0:  # downscale large inputs only; small crops use infer's own resize
                    bgr = cv2.resize(bgr, (int(w * s), int(h * s)),
                                     interpolation=cv2.INTER_AREA)
                ctx_ = autocast if autocast is not None else nullcontext()
                try:
                    # infer_image() expects BGR (it does BGR2RGB internally in
                    # image2tensor) — pass cv2.imread output directly. Do NOT
                    # pre-convert with [:, :, ::-1] (that double-swaps R/B).
                    with ctx_:
                        depth = model.infer_image(bgr, input_size=input_size)
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    torch.cuda.empty_cache()
                    fb = ctx.a.depth_fallback
                    print(f"  OOM at {input_size}px, retry {rgb} at {fb}px")
                    b2 = cv2.imread(rgb)
                    h2, w2 = b2.shape[:2]
                    s2 = fb / max(h2, w2)
                    if s2 < 1.0:
                        b2 = cv2.resize(b2, (int(w2 * s2), int(h2 * s2)),
                                        interpolation=cv2.INTER_AREA)
                    with ctx_:
                        depth = model.infer_image(b2, input_size=fb)
                    n_oom_fallback += 1
                d = depth.astype(np.float64)
                lo, hi = d.min(), d.max()
                dn = ((d - lo) / (hi - lo + 1e-8) * 65535.0).astype(np.uint16) \
                    if hi > lo else np.zeros_like(d, dtype=np.uint16)
                cv2.imwrite(str(out), dn)
                n_ok += 1
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    import torch as _t
                    _t.cuda.empty_cache()
                    print(f"  OOM, skipped (retry later): {rgb}")
                else:
                    print(f"  err: {rgb} {e}")
    return n_ok, n_skip, n_oom_fallback


def stage_depth(ctx):
    import pandas as pd
    import torch
    from huggingface_hub import hf_hub_download
    print(f"[2] pseudo-depth ({ctx.a.depth_model}, frozen offline, PDF Step 2)")
    sys.path.insert(0, str(SCRIPT_DIR))
    from depth_anything_v2.dpt import DepthAnythingV2
    spec = MODEL_SPECS[ctx.a.depth_model]
    local_ckpt = ctx.model_cache / spec["file"]
    if not local_ckpt.exists():
        print(f"  downloading {ctx.a.depth_model} weights (one-time)...")
        ckpt = hf_hub_download(repo_id=spec["repo"], filename=spec["file"], repo_type="model")
        shutil.copy(ckpt, local_ckpt)
    else:
        print(f"  weights cached: {local_ckpt.name} ({local_ckpt.stat().st_size/1e6:.0f} MB)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "depth on CPU is impractical — enable the RTX 3050 (CUDA)."
    model = DepthAnythingV2(encoder=spec["encoder"], features=spec["features"],
                            out_channels=spec["out_channels"])
    model.load_state_dict(torch.load(str(local_ckpt), map_location="cpu"))
    model = model.to(device).eval()
    use_fp16 = (not ctx.a.no_fp16) and device == "cuda"
    if use_fp16:
        model = model.half()
    print(f"  model {ctx.a.depth_model} on {device} | fp16={use_fp16} | "
          f"input cap {ctx.a.depth_input}px (fallback {ctx.a.depth_fallback}px)")

    dfs = [pd.read_csv(ctx.split_dir / f"trial{ctx.a.trial}_{s}.txt") for s in ["train", "val", "test"]]
    all_rgb = sorted(set(sum([d.rgb.tolist() for d in dfs], [])))
    todo = [p for p in all_rgb if not pseudo_path_for(ctx, p).exists()]
    print(f"  total RGBs: {len(all_rgb)} | todo: {len(todo)} (existing skipped)")
    if ctx.a.depth_max is not None:
        todo = todo[:ctx.a.depth_max]
        print(f"  SMOKE: limited to first {len(todo)} missing images (--depth-max)")
    if not todo:
        print("  nothing to do.")
        return
    print("  Tip: small ~= 0.06-0.15s/img (~1hr full); large@336 fp16 ~= 0.5-1.0s/img (~5-10hr).")
    n_ok, n_skip, n_fb = run_depth_for_list(
        model, todo, ctx, desc=f"depth-{ctx.a.depth_model}", input_size=ctx.a.depth_input,
        use_fp16=use_fp16, device=device)
    done = sum(1 for p in all_rgb if pseudo_path_for(ctx, p).exists())
    print(f"  wrote {n_ok}, already-done {n_skip}, OOM-fallback {n_fb} | done {done}/{len(all_rgb)}")


# ---------------------------------------------------------------- Sec 7 training
# NOTE: FusionDataset lives at module level (not inside a function) so that
# Windows spawn-based DataLoader workers (num_workers>0) can pickle it.
# Locally-defined classes cannot cross the spawn boundary -> loader hang.
_RGB_MEAN = [0.485, 0.456, 0.406]
_RGB_STD = [0.229, 0.224, 0.225]


def _make_train_tf(s):
    import torchvision.transforms as T
    return T.Compose([T.Resize((s, s)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2, 0.05), T.ToTensor(),
                      T.Normalize(_RGB_MEAN, _RGB_STD)])


def _make_eval_tf(s):
    import torchvision.transforms as T
    return T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(_RGB_MEAN, _RGB_STD)])


def _load_rgb_tensor(path, tf):
    from PIL import Image
    return tf(Image.open(path).convert("RGB"))


def _load_depth_tensor(path, tf, S):
    import numpy as np
    import cv2
    from PIL import Image
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if d is None:
        arr = np.zeros((S, S), dtype=np.float32)
    else:
        d = d.astype(np.float32)
        d[d == 0] = np.nan  # sensor missing=0 -> ignore in norm
        lo, hi = np.nanmin(d), np.nanmax(d)
        if not np.isfinite(lo) or hi <= lo:
            arr = np.zeros_like(d, dtype=np.float32)
        else:
            arr = np.nan_to_num((d - lo) / (hi - lo), nan=0.0)
            if arr.shape[0] != S or arr.shape[1] != S:
                arr = cv2.resize(arr, (S, S), interpolation=cv2.INTER_LINEAR)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    return tf(Image.merge("RGB", (img, img, img)))


def _pseudo_path_for_dirs(rgb, data_dir, pseudo_dir):
    rgb = Path(rgb)
    try:
        rel = rgb.relative_to(data_dir)
    except Exception:
        rel = Path(rgb.parent.name) / rgb.name
    return Path(pseudo_dir) / rel.parent / (rgb.stem + "_pseudo.png")


class FusionDataset(Dataset):
    """RGB + depth classification dataset. All constructor args are plain
    picklable types (str/Path/int) so instances survive Windows spawn."""
    def __init__(self, csv_path, split, depth_source="pseudo", img_size=224,
                 data_dir="", pseudo_dir=""):
        import pandas as pd
        self.rows = pd.read_csv(csv_path).reset_index(drop=True)
        self.tf = _make_train_tf(img_size) if split == "train" else _make_eval_tf(img_size)
        self.depth_tf = _make_eval_tf(img_size)  # depth branch never augmented (PDF Step 1)
        self.S = img_size
        self.depth_source = depth_source
        self.data_dir = str(data_dir)
        self.pseudo_dir = str(pseudo_dir)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        r = self.rows.iloc[i]
        xr = _load_rgb_tensor(r["rgb"], self.tf)
        if self.depth_source == "none":
            xd = torch.zeros_like(xr)
        elif self.depth_source == "sensor":
            xd = _load_depth_tensor(r["sensor_depth"], self.depth_tf, self.S)
        else:
            pp = _pseudo_path_for_dirs(r["rgb"], self.data_dir, self.pseudo_dir)
            xd = _load_depth_tensor(str(pp), self.depth_tf, self.S)
        return xr, xd, int(r["label"])


def get_loaders(ctx):
    # Backward-compat shim: returns the module-level class bound to this ctx
    # via functools.partial (still picklable: class + plain args).
    import functools
    return functools.partial(FusionDataset, img_size=ctx.a.img_size,
                             data_dir=str(ctx.data_dir), pseudo_dir=str(ctx.pseudo_dir))


def train_exp(ctx, GatedClassifier, exp, seed, C, device):
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    cfg = EXPS[exp]
    FusionDataset = get_loaders(ctx)
    nw = ctx.a.num_workers
    kw = dict(batch_size=ctx.a.batch, num_workers=nw, pin_memory=True)
    if nw > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    tr = DataLoader(FusionDataset(ctx.split_dir / f"trial{ctx.a.trial}_train.txt", "train", cfg["depth_source"]),
                    shuffle=True, **kw)
    va = DataLoader(FusionDataset(ctx.split_dir / f"trial{ctx.a.trial}_val.txt", "val", cfg["depth_source"]), **kw)
    torch.manual_seed(seed)
    np.random.seed(seed)
    expdir = ctx.ckpt_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}" / exp / f"seed{seed}"
    expdir.mkdir(parents=True, exist_ok=True)
    if cfg["use_depth"] == "depthonly":
        net = GatedClassifier(C, "scalar", True)
    else:
        net = GatedClassifier(C, cfg["mode"], bool(cfg["use_depth"]))
    net.to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  [{exp}/s{seed}] params: {n_params/1e6:.2f}M")
    opt = torch.optim.AdamW(net.parameters(), lr=ctx.a.lr, weight_decay=ctx.a.wd)
    ce = nn.CrossEntropyLoss()
    use_amp = (not ctx.a.no_fp16) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_ep, best_f1, wait = 1, -1.0, 0
    last = expdir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start_ep, best_f1 = ck["epoch"] + 1, ck["best_f1"]
        print(f"  [{exp}/s{seed}] resumed from epoch {ck['epoch']} (best val macro-F1 {best_f1:.4f})",
              flush=True)
    accum = max(1, ctx.a.accum)
    eff = ctx.a.batch * accum
    print(f"  [{exp}/s{seed}] batch {ctx.a.batch} x accum {accum} = eff {eff} | amp={use_amp} | workers={nw}",
          flush=True)
    from tqdm import tqdm
    ep_times = []
    for ep in range(start_ep, ctx.a.epochs + 1):
        net.train()
        tot, t0 = 0.0, time.time()
        opt.zero_grad(set_to_none=True)
        pbar = tqdm(tr, desc=f"  [{exp}/s{seed}] ep{ep} train", leave=False,
                    mininterval=10.0, maxinterval=60.0)
        for step, (xr, xd, y) in enumerate(pbar):
            xr, xd, y = (xr.to(device, non_blocking=True), xd.to(device, non_blocking=True),
                         y.to(device, non_blocking=True))
            with torch.amp.autocast("cuda", enabled=use_amp):
                if cfg["use_depth"] == "depthonly":
                    logits = net.fc(net.dep(xd))
                else:
                    logits, _aux = net(xr, xd)
                loss = ce(logits, y) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * accum * len(y)
            if step % 100 == 0:
                pbar.set_postfix(loss=f"{tot / ((step + 1) * ctx.a.batch):.4f}",
                                 it_s=f"{(step + 1) / max(1e-6, time.time() - t0):.1f}")
        pbar.close()
        if len(tr) % accum != 0:  # flush remainder grads
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        net.eval()
        preds, gold = [], []
        with torch.no_grad():
            for xr, xd, y in tqdm(va, desc=f"  [{exp}/s{seed}] ep{ep} val", leave=False,
                                  mininterval=10.0, maxinterval=60.0):
                xr, xd = xr.to(device, non_blocking=True), xd.to(device, non_blocking=True)
                logits = net.fc(net.dep(xd)) if cfg["use_depth"] == "depthonly" else net(xr, xd)[0]
                preds += logits.argmax(1).cpu().tolist()
                gold += y.tolist()
        from sklearn.metrics import f1_score
        f1 = f1_score(gold, preds, average="macro", zero_division=0)
        acc = sum(p == g for p, g in zip(preds, gold)) / len(gold)
        print(f"  [{exp}/s{seed}] ep{ep} loss {tot/len(tr.dataset):.4f} val acc {acc:.4f} "
              f"macro-F1 {f1:.4f} ({time.time()-t0:.0f}s)", flush=True)
        ep_times.append(time.time() - t0)
        torch.save({"epoch": ep, "net": net.state_dict(), "opt": opt.state_dict(), "best_f1": best_f1}, last)
        if f1 > best_f1:
            best_f1, wait = f1, 0
            torch.save({"epoch": ep, "net": net.state_dict(), "best_f1": f1}, expdir / "best.pt")
        else:
            wait += 1
            if wait >= ctx.a.patience:
                print(f"  early stop at ep{ep} (best {best_f1:.4f})")
                break
    # PDF Sec 11 Params/Time: persist per-run cost alongside the checkpoint
    avg_ep = sum(ep_times) / len(ep_times) if ep_times else 0.0
    (expdir / "run_info.json").write_text(json.dumps(dict(
        exp=exp, seed=seed, params=n_params, params_M=round(n_params / 1e6, 2),
        epochs_run=len(ep_times), avg_epoch_s=round(avg_ep, 1),
        total_train_s=round(sum(ep_times), 1), best_val_macroF1=round(best_f1, 4),
        batch=ctx.a.batch, accum=accum, depth_model=ctx.a.depth_model), indent=1))
    return best_f1


def stage_train(ctx):
    import json
    import pandas as pd
    import torch
    print("[7] train (PDF Steps 7+10, early stop on val macro-F1)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C = len(json.loads((ctx.split_dir / "label_map.json").read_text()))
    _Trunk, GatedClassifier = build_models()
    todo = list(EXPS) if ctx.a.full else FAST_EXPS
    print(f"  exps: {todo} | C={C} | device={device} | epochs={ctx.a.epochs} patience={ctx.a.patience}")
    if ctx.a.smoke_train:
        # Exactly ONE epoch even when resuming: train_exp() loops to
        # ctx.a.epochs, so cap it at (resumed epoch + 1). Otherwise a resume
        # silently runs to --epochs (15) and looks like a hang.
        _seed0 = ctx.seeds[0]
        _last = ctx.ckpt_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}" / "E1_rgb-only" / f"seed{_seed0}" / "last.pt"
        if _last.exists():
            try:
                _resume_ep = int(torch.load(_last, map_location="cpu").get("epoch", 0))
                ctx.a.epochs = _resume_ep + 1
                print(f"  SMOKE: 1 epoch E1 only (--smoke-train), resuming at ep{_resume_ep} -> running ep{_resume_ep + 1}")
            except Exception as e:
                print(f"  SMOKE: 1 epoch E1 only (--smoke-train) (resume-epoch unreadable: {e})")
        else:
            print("  SMOKE: 1 epoch E1 only (--smoke-train)")
            ctx.a.epochs = 1
        print(f"  E1 result: {train_exp(ctx, GatedClassifier, 'E1_rgb-only', _seed0, C, device):.4f}")
        return
    results = []
    for exp in todo:
        for s in ctx.seeds:
            try:
                best = train_exp(ctx, GatedClassifier, exp, s, C, device)
                results.append((exp, s, best))
                pd.DataFrame(results, columns=["exp", "seed", "val_macroF1"]).to_csv(
                    ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_val_progress.csv", index=False)
            except Exception as e:
                print(f"  FAILED: {exp} seed {s}: {e!r}")
    print(pd.DataFrame(results, columns=["exp", "seed", "val_macroF1"]).to_string() if results else "  no results yet")


# ---------------------------------------------------------------- Sec 8 eval
def stage_eval(ctx):
    import json
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    import matplotlib.pyplot as plt
    print("[8] test metrics (PDF Sec 8; test never used for tuning)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C = len(json.loads((ctx.split_dir / "label_map.json").read_text()))
    inv = {v: k for k, v in json.loads((ctx.split_dir / "label_map.json").read_text()).items()}
    _Trunk, GatedClassifier = build_models()
    FusionDataset = get_loaders(ctx)

    def test_metrics(exp, seed):
        ck = ctx.ckpt_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}" / exp / f"seed{seed}" / "best.pt"
        assert ck.exists(), f"missing {ck} — train first"
        cfg = EXPS[exp]
        te = DataLoader(FusionDataset(ctx.split_dir / f"trial{ctx.a.trial}_test.txt", "test", cfg["depth_source"]),
                        batch_size=ctx.a.batch, num_workers=0)
        if cfg["use_depth"] == "depthonly":
            net = GatedClassifier(C, "scalar", True)
        elif not cfg["use_depth"]:
            net = GatedClassifier(C, "scalar", False)
        else:
            net = GatedClassifier(C, cfg["mode"], True)
        net.load_state_dict(torch.load(ck, map_location=device)["net"])
        net.to(device).eval()
        P, G = [], []
        with torch.no_grad():
            for xr, xd, y in te:
                xr, xd = xr.to(device), xd.to(device)
                if cfg["use_depth"] == "depthonly":
                    logits = net.fc(net.dep(xd))
                elif not cfg["use_depth"]:
                    logits = net.fc(net.rgb(xr))
                else:
                    logits = net(xr, xd)[0]
                P += logits.argmax(1).cpu().tolist()
                G += y.tolist()
        acc = accuracy_score(G, P)
        mp, mr, mf, _ = precision_recall_fscore_support(G, P, average="macro", zero_division=0)
        wf = precision_recall_fscore_support(G, P, average="weighted", zero_division=0)[2]
        per = precision_recall_fscore_support(G, P, average=None, zero_division=0)[2]
        return dict(exp=exp, seed=seed, acc=acc, macroP=mp, macroR=mr, macroF1=mf,
                    weightedF1=wf, perF1=per, y_true=G, y_pred=P)

    rows = []
    for exp in (list(EXPS) if ctx.a.full else FAST_EXPS):
        for s in ctx.seeds:
            try:
                m = test_metrics(exp, s)
                rows.append(m)
                print(f"  {exp}/s{s}: acc {m['acc']:.4f} macroF1 {m['macroF1']:.4f} wF1 {m['weightedF1']:.4f}")
            except Exception as e:
                print(f"  skip: {exp} seed {s}: {e}")
    if not rows:
        print("  No trained exps yet — run --stage train first.")
        return
    t = pd.DataFrame([{k: v for k, v in r.items() if k not in ("perF1", "y_true", "y_pred")} for r in rows])
    agg = t.groupby("exp")[["acc", "macroP", "macroR", "macroF1", "weightedF1"]].agg(["mean", "std"])
    print(agg.round(4).to_string())
    agg.to_csv(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_result_table.csv")
    # PDF Sec 8 "stronger paper": 95% CI per exp + paired comparison of the
    # proposed gated model vs the RGB-only baseline (same seeds => paired).
    try:
        import numpy as _np
        try:
            from scipy.stats import t as _t_dist, ttest_rel as _ttest_rel
            _has_scipy = True
        except Exception:
            _t_dist, _ttest_rel, _has_scipy = None, None, False
        ci_rows = []
        for exp, g in t.groupby("exp"):
            for metric in ["acc", "macroF1", "weightedF1"]:
                v = g[metric].to_numpy(dtype=float)
                n = len(v)
                mean, std = float(_np.mean(v)), float(_np.std(v, ddof=1)) if n > 1 else 0.0
                if n >= 2:
                    if _has_scipy and n >= 3:
                        from scipy.stats import t as _td
                        h = float(_td.ppf(0.975, n - 1) * std / _np.sqrt(n))
                    else:  # n == 2 or no scipy: normal approx (conservative note)
                        h = float(1.96 * std / _np.sqrt(n))
                    lo, hi = mean - h, mean + h
                else:
                    h, lo, hi = 0.0, mean, mean
                ci_rows.append(dict(exp=exp, metric=metric, n=n,
                                    mean=round(mean, 4), std=round(std, 4),
                                    ci95_half=round(h, 4),
                                    ci95_lo=round(lo, 4), ci95_hi=round(hi, 4)))
        ci_df = pd.DataFrame(ci_rows)
        print("  95% CI (mean +/- half-width; t-based when n>=3 and scipy present, else normal approx):")
        print(ci_df.to_string(index=False))
        ci_df.to_csv(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_result_ci.csv", index=False)
        piv = t.pivot_table(index="seed", columns="exp", values="macroF1")
        comp_rows = []
        for prop in ["E5_channel-gate", "E4_scalar-gate"]:
            base = "E1_rgb-only"
            if prop in piv.columns and base in piv.columns:
                sub = piv[[base, prop]].dropna()
                n = len(sub)
                if n >= 2:
                    diff = (sub[prop] - sub[base]).to_numpy(dtype=float)
                    md = float(_np.mean(diff))
                    sd = float(_np.std(diff, ddof=1))
                    wins = int((diff > 0).sum())
                    if _has_scipy and n >= 3:
                        tres = _ttest_rel(sub[prop].to_numpy(), sub[base].to_numpy())
                        stat, pval = float(tres.statistic), float(tres.pvalue)
                        from scipy.stats import t as _td2
                        h = float(_td2.ppf(0.975, n - 1) * sd / _np.sqrt(n))
                    else:
                        stat, pval, h = float("nan"), float("nan"), float(1.96 * sd / _np.sqrt(n))
                    comp_rows.append(dict(comparison=f"{prop}_vs_{base}", n=n,
                                          mean_diff=round(md, 4), std_diff=round(sd, 4),
                                          ci95_half_diff=round(h, 4),
                                          ci95_lo_diff=round(md - h, 4), ci95_hi_diff=round(md + h, 4),
                                          wins=f"{wins}/{n}",
                                          paired_t=round(stat, 3) if _np.isfinite(stat) else "",
                                          paired_p=pval if _np.isfinite(pval) else ""))
                    print(f"  paired {prop} vs {base} (macroF1, n={n}): "
                          f"mean diff {md:+.4f} 95%CI [{md-h:+.4f},{md+h:+.4f}] wins {wins}/{n}"
                          + (f" paired-t {stat:.3f} p={pval:.3g}" if _np.isfinite(stat) else
                             " (t/p need n>=3 + scipy; CI is normal approx)"))
                else:
                    print(f"  paired {prop} vs {base}: need >=2 shared seeds (have {n}) — "
                          f"rerun train/eval with e.g. --seeds 0,1,2.")
        if comp_rows:
            pd.DataFrame(comp_rows).to_csv(
                ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_paired_comparison.csv", index=False)
        elif "E1_rgb-only" not in piv.columns:
            print("  paired comparison skipped: E1_rgb-only not in this eval "
                  "(use --full or default fast set which includes E1/E5).")
    except Exception as e:
        print(f"  warn: CI/paired comparison skipped: {e!r}")
    # PDF Sec 11 Params/Time: collect per-run cost written by train_exp (run_info.json)
    pt_rows = []
    for exp in (list(EXPS) if ctx.a.full else FAST_EXPS):
        for s in ctx.seeds:
            ri = ctx.ckpt_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}" / exp / f"seed{s}" / "run_info.json"
            if ri.exists():
                try:
                    pt_rows.append(json.loads(ri.read_text()))
                except Exception as e:
                    print(f"  warn: unreadable {ri}: {e}")
    if pt_rows:
        pt = pd.DataFrame(pt_rows)
        pt_agg = pt.groupby("exp").agg(params_M=("params_M", "max"),
                                        avg_epoch_s_mean=("avg_epoch_s", "mean"),
                                        avg_epoch_s_std=("avg_epoch_s", "std"),
                                        total_train_s=("total_train_s", "sum"))
        print("  Params/Time (PDF Sec 11):")
        print(pt_agg.round(1).to_string())
        pt_agg.to_csv(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_params_time.csv")
    else:
        print("  (no run_info.json found — Params/Time table skipped; rerun --stage train)")
    r0 = sorted(rows, key=lambda r: r["macroF1"], reverse=True)[0]
    per = pd.DataFrame({"class": [inv[i] for i in range(C)], "F1": r0["perF1"]}).sort_values("F1")
    per.to_csv(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_{r0['exp']}_perclassF1.csv", index=False)
    print("  per-class worst 5:\n", per.head(5).to_string(), "\n  best 5:\n", per.tail(5).to_string())
    cm = confusion_matrix(r0["y_true"], r0["y_pred"], normalize="true")
    import seaborn as sns
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap="Blues")
    plt.title(f"Normalized confusion matrix — {r0['exp']} ({ctx.a.depth_model} trial {ctx.a.trial})")
    plt.xlabel("pred")
    plt.ylabel("true")
    plt.tight_layout()
    plt.savefig(str(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_{r0['exp']}_confmat.png"), dpi=120)
    plt.close()


# ---------------------------------------------------------------- Sec 9 quality
def stage_quality(ctx):
    import numpy as np
    import pandas as pd
    import cv2
    import matplotlib.pyplot as plt
    from pathlib import Path as P
    from scipy.stats import spearmanr
    print("[9] pseudo-depth quality vs sensor (PDF Sec 9, sampled)")
    te = pd.read_csv(ctx.split_dir / f"trial{ctx.a.trial}_test.txt")
    n_q = min(ctx.a.quality_n, len(te))
    sample = te.sample(n_q, random_state=0)

    def align_scale_shift(pred, gt, valid):
        p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
        A = np.stack([p, np.ones_like(p)], 1)
        (a, b), *_ = np.linalg.lstsq(A, g, rcond=None)
        return (a * pred + b)

    recs = []
    for _, r in sample.iterrows():
        pp = pseudo_path_for(ctx, r["rgb"])
        if not P(pp).exists():
            continue
        pr = cv2.imread(str(pp), cv2.IMREAD_UNCHANGED).astype(np.float32)
        gt = cv2.imread(r["sensor_depth"], cv2.IMREAD_UNCHANGED).astype(np.float32)
        if pr is None or gt is None:
            continue
        h, w = gt.shape
        if pr.shape != gt.shape:
            pr = cv2.resize(pr, (w, h), interpolation=cv2.INTER_LINEAR)
        valid = gt > 0
        if valid.sum() < 200:
            continue
        prn = (pr - pr.min()) / (pr.max() - pr.min() + 1e-8)
        aligned = align_scale_shift(prn, np.nan_to_num(gt, nan=0.0), valid)
        mae = float(np.abs(aligned[valid] - gt[valid]).mean())
        rho = float(spearmanr(prn[valid], gt[valid]).correlation)
        sx = lambda x: cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        sy = lambda x: cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        ex_p = np.stack([sx(prn), sy(prn)], -1)
        ex_g = np.stack([sx(gt / (gt[valid].max() + 1e-8)), sy(gt / (gt[valid].max() + 1e-8))], -1)
        num = (ex_p * ex_g).sum(-1)
        den = np.linalg.norm(ex_p, axis=-1) * np.linalg.norm(ex_g, axis=-1) + 1e-8
        edge = float(np.nanmean(np.where(valid, num / den, np.nan)))
        recs.append(dict(rgb=r["rgb"], category=r["category"], mae=mae, spearman=rho, edge=edge))
    q = pd.DataFrame(recs)
    print(f"  quality sample: {len(q)} images (model={ctx.a.depth_model})")
    if not len(q):
        print("  No quality rows — generate pseudo-depth first (--stage depth).")
        return
    print(q[["mae", "spearman", "edge"]].describe().round(4).to_string())
    q.to_csv(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_depth_quality.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].hist(q.mae, bins=40)
    ax[0].set_title("scale/shift-aligned MAE (mm) lower better")
    ax[1].hist(q.spearman, bins=40)
    ax[1].set_title("rank correlation higher better")
    ax[2].hist(q.edge, bins=40)
    ax[2].set_title("edge agreement higher better")
    plt.tight_layout()
    plt.savefig(str(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_quality_hist.png"), dpi=120)
    plt.close()
    for tag, row in [("best", q.sort_values("mae").iloc[0]), ("worst", q.sort_values("mae").iloc[-1])]:
        rgb = cv2.imread(row["rgb"])[:, :, ::-1]
        pp = cv2.imread(pseudo_path_for(ctx, row["rgb"]), cv2.IMREAD_UNCHANGED)
        gt = cv2.imread(te[te.rgb == row["rgb"]].iloc[0]["sensor_depth"], cv2.IMREAD_UNCHANGED)
        fig, a = plt.subplots(1, 3, figsize=(12, 4))
        a[0].imshow(rgb)
        a[0].set_title(f"{tag} RGB {row['category']}")
        a[1].imshow(pp, cmap="inferno")
        a[1].set_title(f"pseudo MAE {row['mae']:.1f}")
        import numpy as _np
        a[2].imshow(_np.where(gt == 0, _np.nan, gt), cmap="inferno")
        a[2].set_title("sensor (0=missing)")
        for x in a:
            x.axis("off")
        plt.tight_layout()
        plt.savefig(str(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_overlay_{tag}.png"), dpi=120)
        plt.close()
    print("  NOTE: gate-alpha vs quality scatter needs trained E4/E5 alphas — collect alphas on this "
          "same sample, then corr(alpha, -mae). Positive corr supports reliability reading; else "
          "report alpha as adaptive fusion weight. (See --stage alpha, which automates this.)")


# ---------------------------------------------------------------- shared test-tensor helpers (alpha/robust stages)
class _Tensors:
    """Eval-time RGB/depth tensor loading, mirroring get_loaders() (eval_tf only)."""
    def __init__(self, ctx):
        import torchvision.transforms as T
        self.ctx = ctx
        MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        S = ctx.a.img_size
        self.eval_tf = T.Compose([T.Resize((S, S)), T.ToTensor(), T.Normalize(MEAN, STD)])
        self.depth_tf = T.Compose([T.Resize((S, S)), T.ToTensor(), T.Normalize(MEAN, STD)])
        self.S = S

    def rgb(self, path, pil_img=None):
        from PIL import Image
        img = pil_img if pil_img is not None else Image.open(path).convert("RGB")
        return self.eval_tf(img)

    def depth_pseudo(self, rgb_path):
        return self.depth_from_file(str(pseudo_path_for(self.ctx, rgb_path)))

    def depth_sensor(self, sensor_path):
        return self.depth_from_file(sensor_path)

    def depth_from_file(self, path):
        import numpy as np
        import cv2
        from PIL import Image
        S = self.S
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if d is None:
            arr = np.zeros((S, S), dtype=np.float32)
        else:
            d = d.astype(np.float32)
            d[d == 0] = np.nan  # sensor missing=0 -> ignore in norm
            lo, hi = np.nanmin(d), np.nanmax(d)
            if not np.isfinite(lo) or hi <= lo:
                arr = np.zeros_like(d, dtype=np.float32)
            else:
                arr = np.nan_to_num((d - lo) / (hi - lo), nan=0.0)
                if arr.shape[0] != S or arr.shape[1] != S:
                    arr = cv2.resize(arr, (S, S), interpolation=cv2.INTER_LINEAR)
        img = Image.fromarray((arr * 255).astype(np.uint8))
        return self.depth_tf(Image.merge("RGB", (img, img, img)))

    def load_net(self, GatedClassifier, exp, seed, C, device):
        import torch
        ck = (self.ctx.ckpt_dir / f"trial{self.ctx.a.trial}_{self.ctx.a.depth_model}"
              / exp / f"seed{seed}" / "best.pt")
        assert ck.exists(), f"missing {ck} — train {exp} first"
        cfg = EXPS[exp]
        if cfg["use_depth"] == "depthonly":
            net = GatedClassifier(C, "scalar", True)
        elif not cfg["use_depth"]:
            net = GatedClassifier(C, "scalar", False)
        else:
            net = GatedClassifier(C, cfg["mode"], True)
        net.load_state_dict(torch.load(ck, map_location=device)["net"])
        return net.to(device).eval(), cfg


# ---------------------------------------------------------------- RQ5 alpha-vs-quality (PDF Sec 9)
def stage_alpha(ctx):
    import json
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr
    print("[alpha] learned-alpha vs pseudo-depth quality (PDF Sec 9 / RQ5)")
    q_path = ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_depth_quality.csv"
    if not q_path.exists():
        print(f"  depth_quality.csv missing — run --stage quality first (same --quality-n={ctx.a.quality_n}).")
        return
    q = pd.read_csv(q_path)
    print(f"  quality rows: {len(q)}")
    label_map = ctx.split_dir / "label_map.json"
    if not label_map.exists():
        print(f"  label_map.json missing — run --stage splits first ({ctx.split_dir}).")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C = len(json.loads(label_map.read_text()))
    _Trunk, GatedClassifier = build_models()
    T = _Tensors(ctx)
    seed = ctx.seeds[0]
    series = {}
    for exp, tag in [("E4_scalar-gate", "alpha_scalar_E4"), ("E5_channel-gate", "alpha_chanmean_E5")]:
        try:
            net, _cfg = T.load_net(GatedClassifier, exp, seed, C, device)
        except AssertionError as e:
            print(f"  skip {exp}: {e}")
            continue
        vals = []
        net.eval()
        with torch.no_grad():
            for _, r in q.iterrows():
                try:
                    xr = T.rgb(r["rgb"]).unsqueeze(0).to(device)
                    xd = T.depth_pseudo(r["rgb"]).unsqueeze(0).to(device)
                    _logits, a = net(xr, xd)
                    a = a.detach().cpu().numpy()
                    vals.append(float(a.mean()))
                except Exception as e:
                    print(f"  warn: {r['rgb']}: {e}")
                    vals.append(float("nan"))
        series[tag] = vals
        print(f"  collected {tag}: {len(vals)} alphas (seed {seed})")
    if not series:
        print("  No gated checkpoints (E4/E5) — run --stage train --full first.")
        return
    out = q.copy()
    for k, v in series.items():
        out[k] = v
    out["neg_mae"] = -out["mae"]
    print("  corr(alpha, -mae): positive => alpha behaves like reliability (PDF Sec 9); "
          "near-zero/negative => report alpha as adaptive fusion weight (PDF Sec 6/13).")
    for k in series:
        sub = out[[k, "neg_mae"]].dropna()
        if len(sub) < 10:
            print(f"  {k}: too few points ({len(sub)}) for corr")
            continue
        pr = pearsonr(sub[k], sub["neg_mae"])
        sr = spearmanr(sub[k], sub["neg_mae"])
        print(f"  {k}: pearson r={pr.statistic:.3f} (p={pr.pvalue:.3g}) | "
              f"spearman rho={sr.correlation:.3f} (p={sr.pvalue:.3g}) | n={len(sub)}")
    out.to_csv(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_alpha_quality.csv", index=False)
    n = len(series)
    fig, ax = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        ax = [ax]
    for a_, k in zip(ax, series):
        sub = out[[k, "mae"]].dropna()
        a_.scatter(sub["mae"], sub[k], s=8, alpha=0.5)
        a_.set_xlabel("scale/shift-aligned MAE (mm) -> better quality on LEFT")
        a_.set_ylabel(k)
        a_.set_title(f"{k} vs pseudo-depth error")
    plt.tight_layout()
    plt.savefig(str(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_alpha_scatter.png"), dpi=120)
    plt.close()
    print(f"  saved alpha_quality.csv + alpha_scatter.png (seed {seed})")


# ---------------------------------------------------------------- RQ4 degraded-RGB robustness (PDF Sec 12)
# Protocol: degrade the TEST RGB only (clean pseudo-depth reused — documented
# limitation: isolates RGB-branch/fusion robustness; a fully degraded pipeline
# would also re-run depth inference on degraded RGB). Levels: clean, blur r=1,
# blur r=2, gaussian noise sigma=0.05/0.10 (on [0,1]).
def stage_robust(ctx):
    import json
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image, ImageFilter
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    print("[robust] degraded-RGB robustness (PDF RQ4)")
    print("  NOTE: depth branch reuses CLEAN pseudo-depth; only RGB is degraded.")
    test_txt = ctx.split_dir / f"trial{ctx.a.trial}_test.txt"
    label_map = ctx.split_dir / "label_map.json"
    if not label_map.exists() or not test_txt.exists():
        print(f"  splits missing — run --stage splits first ({ctx.split_dir}).")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C = len(json.loads(label_map.read_text()))
    _Trunk, GatedClassifier = build_models()
    T = _Tensors(ctx)
    te = pd.read_csv(test_txt).reset_index(drop=True)

    # Single RNG for all noise levels: np.random.default_rng(0) created per-image
    # would emit the IDENTICAL noise field for every image — must draw sequentially.
    _rng = np.random.default_rng(0)

    def degrade(img, level):
        if level == "clean":
            return img
        if level.startswith("blur"):
            r = int(level.replace("blur", ""))
            return img.filter(ImageFilter.GaussianBlur(radius=r))
        if level.startswith("noise"):
            sigma = float(level.replace("noise", ""))
            arr = np.asarray(img).astype(np.float32) / 255.0
            arr = np.clip(arr + _rng.normal(0, sigma, arr.shape), 0, 1)
            return Image.fromarray((arr * 255).astype(np.uint8))
        raise ValueError(level)

    LEVELS = ["clean", "blur1", "blur2", "noise0.05", "noise0.10"]
    exps = list(EXPS) if ctx.a.full else FAST_EXPS
    BS = max(1, ctx.a.batch)  # batched inference: same VRAM footprint as eval
    rows = []
    for exp in exps:
        cfg = EXPS[exp]
        for s in ctx.seeds:
            try:
                net, _c = T.load_net(GatedClassifier, exp, s, C, device)
            except AssertionError as e:
                print(f"  skip {exp}/s{s}: {e}")
                continue
            for lv in LEVELS:
                P, G = [], []
                net.eval()
                with torch.no_grad():
                    # Pre-load + degrade on CPU, then forward in batches of BS.
                    xr_all, xd_all = [], []
                    for _, r in te.iterrows():
                        img = degrade(Image.open(r["rgb"]).convert("RGB"), lv)
                        xr_all.append(T.rgb(r["rgb"], pil_img=img))
                        if cfg["depth_source"] == "none":
                            xd_all.append(torch.zeros_like(xr_all[-1]))
                        elif cfg["depth_source"] == "sensor":
                            xd_all.append(T.depth_sensor(r["sensor_depth"]))
                        else:
                            xd_all.append(T.depth_pseudo(r["rgb"]))
                    G = [int(v) for v in te["label"].tolist()]
                    for i in range(0, len(xr_all), BS):
                        xb = torch.stack(xr_all[i:i + BS]).to(device)
                        db = torch.stack(xd_all[i:i + BS]).to(device)
                        if cfg["use_depth"] == "depthonly":
                            logits = net.fc(net.dep(db))
                        elif not cfg["use_depth"]:
                            logits = net.fc(net.rgb(xb))
                        else:
                            logits = net(xb, db)[0]
                        P += logits.argmax(1).cpu().tolist()
                acc = accuracy_score(G, P)
                mf = precision_recall_fscore_support(G, P, average="macro", zero_division=0)[2]
                rows.append(dict(exp=exp, seed=s, level=lv, acc=round(acc, 4), macroF1=round(float(mf), 4)))
                print(f"  {exp}/s{s}/{lv}: acc {acc:.4f} macroF1 {mf:.4f}")
    if not rows:
        print("  nothing evaluated — run --stage train first.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(ctx.metric_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}_robust.csv", index=False)
    piv = df.groupby(["level", "exp"])["macroF1"].mean().unstack("exp")
    print("  macroF1 by degradation level (mean over seeds):")
    print(piv.round(4).to_string())
    print("  RQ4 read: smaller drop clean->noise/blur for depth-assisted exps (E4/E5) vs E1 "
          "=> pseudo-depth improves robustness; else report no robustness gain.")


# ---------------------------------------------------------------- loader self-test (Windows spawn check)
def stage_loadertest(ctx):
    """Iterate 10 batches through a real pseudo-depth loader. Proves
    num_workers>0 pickling works on this machine before a long train run."""
    import time
    from torch.utils.data import DataLoader
    print(f"[loadertest] workers={ctx.a.num_workers} batch={ctx.a.batch} (E3-style pseudo branch)")
    ds = FusionDataset(str(ctx.split_dir / f"trial{ctx.a.trial}_train.txt"), "train", "pseudo",
                       img_size=ctx.a.img_size, data_dir=str(ctx.data_dir),
                       pseudo_dir=str(ctx.pseudo_dir))
    print(f"  dataset N={len(ds)}", flush=True)
    kw = dict(batch_size=ctx.a.batch, num_workers=ctx.a.num_workers, pin_memory=True)
    if ctx.a.num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    dl = DataLoader(ds, shuffle=True, **kw)
    t0 = time.time()
    for b, (xr, xd, y) in enumerate(dl):
        print(f"  batch {b}: xr {tuple(xr.shape)} xd {tuple(xd.shape)} t={time.time()-t0:.1f}s",
              flush=True)
        if b >= 9:
            break
    print(f"  LOADERS OK total={time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------- Sec 10 zip
def stage_zip(ctx):
    print("[10] zip results (small: ckpt + metrics + splits + manifest; pseudo-depth excluded)")
    zip_name = f"run_trial{ctx.a.trial}_{ctx.a.depth_model}_small.zip"
    out_zip = ctx.root / zip_name
    cands = [ctx.ckpt_dir / f"trial{ctx.a.trial}_{ctx.a.depth_model}",
             ctx.metric_dir, ctx.split_dir, ctx.manifest]
    cands = [Path(c) for c in cands]
    missing = [str(c) for c in cands if not c.exists()]
    if missing:
        print("  WARNING — missing (skipped):")
        [print("   ", m) for m in missing]
    existing = [c for c in cands if c.exists()]
    assert existing, "nothing to zip — run train/eval first"
    ALLOW = {".pt", ".csv", ".txt", ".json", ".png", ".log", ".md"}
    files = []
    for c in existing:
        if c.is_file():
            files.append(c)
        else:
            for f in sorted(c.rglob("*")):
                if f.is_file() and f.suffix.lower() in ALLOW and f.stat().st_size < 200_000_000:
                    files.append(f)
    print(f"  files: {len(files)} | uncompressed {sum(f.stat().st_size for f in files)/1e6:.1f} MB")

    def newest(paths):
        return max((f.stat().st_mtime for f in paths), default=0)
    rebuild = not (out_zip.exists() and files and out_zip.stat().st_mtime >= newest(files))
    if not rebuild:
        print(f"  skip rebuild (up to date): {zip_name} ({out_zip.stat().st_size/1e6:.1f} MB)")
    else:
        if out_zip.exists():
            out_zip.unlink()
        with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in files:
                try:
                    arc = f.relative_to(ctx.root)
                except Exception:
                    arc = Path(f.name)
                z.write(f, arc)
        print(f"  built {out_zip} ({out_zip.stat().st_size/1e6:.1f} MB)")
    with zipfile.ZipFile(out_zip) as z:
        names = z.namelist()
    print(f"  entries: {len(names)}")
    [print("   ", n) for n in names[:15]]
    assert any(n.endswith("best.pt") for n in names), "no best.pt in zip — train first"
    assert any(n.endswith(".csv") for n in names), "no csv metrics in zip — run eval first"
    print("  NOTE: pseudo-depth/ is NOT in this zip (GBs) — it stays in run-local for reuse.")


# ---------------------------------------------------------------- main
STAGES = ["download", "manifest", "splits", "smoke", "depth", "train", "eval",
          "quality", "alpha", "robust", "zip", "loadertest"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Depth-assisted classification, local RTX 3050 6GB runner.")
    p.add_argument("--stage", default="all",
                   help="comma list or 'all'. Choices: " + ",".join(STAGES) + ",all")
    p.add_argument("--root", default=str(SCRIPT_DIR / "run-local"), help="workspace dir")
    p.add_argument("--depth-model", default="small", choices=["small", "base", "large"],
                   help="Depth Anything V2 size. Default small (smoke). Use large for overnight run.")
    p.add_argument("--depth-input", type=int, default=336,
                   help="max-side px for depth inference (336 fits 6GB even for large)")
    p.add_argument("--depth-fallback", type=int, default=280, help="retry size after OOM")
    p.add_argument("--depth-max", type=int, default=None,
                   help="limit depth to first N missing images (smoke, e.g. 200)")
    p.add_argument("--no-fp16", action="store_true", help="disable fp16/AMP (slower, more VRAM)")
    p.add_argument("--trial", type=int, default=1, help="official split trial 1..10")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch", type=int, default=20, help="per-step batch (6GB-safe); x --accum = effective")
    p.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seeds", default="0", help="comma seeds, e.g. 0 or 0,1,2")
    p.add_argument("--full", action="store_true", help="all E1-E7 (default: fast E1/E3/E5)")
    p.add_argument("--final", action="store_true",
                   help="REPORT preset: forces --full --seeds 0,1,2 --quality-n 1500 "
                        "(full PDF Sec 8/11 table + RQ5 scatter). Combine with --stage all.")
    p.add_argument("--smoke-train", action="store_true", help="1-epoch E1 only")
    p.add_argument("--quality-n", type=int, default=400)
    p.add_argument("--num-workers", type=int, default=0, help="0 = Windows-safe; >0 may hang on Windows")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.final:  # REPORT preset (PDF Sec 8/11): full ablations, 3 seeds, full quality sample
        a.full = True
        a.seeds = "0,1,2"
        a.quality_n = 1500
        print("[run] --final preset: full=True, seeds=0,1,2, quality_n=1500")
    ctx = Ctx(a)
    stages = STAGES if a.stage == "all" else [s.strip() for s in a.stage.split(",")]
    bad = [s for s in stages if s not in STAGES]
    assert not bad, f"unknown stage(s): {bad} (choices: {STAGES})"
    print(f"[run] {datetime.now():%Y-%m-%d %H:%M} | root={ctx.root} | stages={stages} | "
          f"depth={a.depth_model}@{a.depth_input}px | trial={a.trial} | seeds={ctx.seeds} | full={a.full}")
    if a.num_workers > 0:
        print("  WARNING: num_workers>0 on Windows can hang — if the loader stalls, rerun with --num-workers 0.")
    check_env(ctx)
    if sys.platform == "win32" and stages != ["loadertest"]:
        print("  IMPORTANT (Windows): disable Sleep for this run — sleep mid-epoch stalls "
              "CUDA for hours (seen in logs as tqdm elapsed jumping to hours). Settings > "
              "Power > Sleep=Never, or run: powercfg /change standby-timeout-ac 0", flush=True)
    for s in stages:
        t0 = time.time()
        {"download": stage_download, "manifest": stage_manifest, "splits": stage_splits,
         "smoke": stage_smoke, "depth": stage_depth, "train": stage_train,
         "eval": stage_eval, "quality": stage_quality, "alpha": stage_alpha,
         "robust": stage_robust, "zip": stage_zip, "loadertest": stage_loadertest}[s](ctx)
        print(f"[{s}] done in {time.time()-t0:.0f}s")
    print(f"[run] finished {datetime.now():%H:%M:%S} — rerun the same command any time to resume.")


if __name__ == "__main__":
    main()
