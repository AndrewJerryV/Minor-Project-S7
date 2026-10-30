"""Six-class camera-domain RGB versus RGB+pseudo-depth experiment.

This script builds a small, reproducible object-classification dataset from
Wikimedia Commons camera photographs, generates Depth Anything V2 pseudo-depth, fine-
tunes the existing E1/E4 feature extractors, and evaluates both models on the
same held-out images.

Typical workflow::

    python camera_demo.py probe --root run-local/camera-demo
    python camera_demo.py download --root run-local/camera-demo --max-per-class 120
    python camera_demo.py depth --root run-local/camera-demo
    python camera_demo.py train --root run-local/camera-demo
    python camera_demo.py evaluate --root run-local/camera-demo
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("XFORMERS_FORCE_DISABLE_TRITON", "1")

import cv2
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from Depth_Assisted_Local_RTX3050 import MODEL_SPECS, build_models
from depth_anything_v2.dpt import DepthAnythingV2


PROJECT_ROOT = Path(__file__).resolve().parent
TRIAL1_ROOT = PROJECT_ROOT / "run-local"
CLASS_DESCRIPTION_URL = (
    "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
)
BBOX_URLS = {
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{source_split}/{image_id}.jpg"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class ClassSpec:
    name: str
    open_images_name: str
    mid: str
    commons_category: str


CLASS_SPECS = (
    ClassSpec("stapler", "Stapler", "/m/025fsf", "Staplers"),
    ClassSpec("pen", "Pen", "/m/0k1tl", "Pens"),
    ClassSpec("water_bottle", "Bottle", "/m/04dr76w", "Water bottles"),
    ClassSpec("computer_mouse", "Computer mouse", "/m/020lf", "Computer mice"),
    ClassSpec("scissors", "Scissors", "/m/01lsmm", "Scissors"),
    ClassSpec("cell_phone", "Mobile phone", "/m/050k8", "Mobile phones"),
)


COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_HEADERS = {
    # Wikimedia's image CDN blocks Python's default UA and requires a
    # browser-compatible requester. The source page and licence remain in the
    # manifest for every downloaded image.
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DepthCameraDataset/1.0"
}


def request_with_retry(
    url: str,
    *,
    attempts: int = 6,
    delay: float = 1.0,
    **kwargs: object,
) -> requests.Response:
    """GET with bounded backoff for Wikimedia/API throttling and 5xx errors."""
    last_response: requests.Response | None = None
    for attempt in range(attempts):
        response = requests.get(url, **kwargs)
        last_response = response
        if response.status_code not in {429, 500, 502, 503, 504}:
            return response
        if attempt + 1 < attempts:
            retry_after = response.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else delay * (2**attempt)
            if response.raw is not None:
                response.close()
            time.sleep(wait)
    assert last_response is not None
    return last_response


def commons_candidate(page: dict[str, object]) -> dict[str, object] | None:
    """Normalize one Wikimedia Commons API page if it is a camera JPEG."""
    image_info = page.get("imageinfo") or []
    if not image_info:
        return None
    info = image_info[0]
    if info.get("mime") != "image/jpeg":
        return None
    if int(info.get("width", 0)) < 128 or int(info.get("height", 0)) < 128:
        return None
    download_url = info.get("thumburl") or info.get("url")
    if not download_url:
        return None
    # MediaWiki appends analytics query parameters that upload.wikimedia.org
    # rejects for direct media requests.
    download_url = str(download_url).split("?", 1)[0]
    metadata = info.get("extmetadata") or {}

    def metadata_value(key: str) -> str:
        value = metadata.get(key, {})
        return str(value.get("value", "")) if isinstance(value, dict) else ""

    page_id = str(page.get("pageid"))
    return {
        "image_id": f"commons-{page_id}",
        "title": str(page.get("title", "")),
        "download_url": download_url,
        "source_url": str(info.get("descriptionurl", "")),
        "license": metadata_value("LicenseShortName"),
        "artist": metadata_value("Artist"),
    }


def commons_candidates(category: str, cache_file: Path | None = None) -> list[dict[str, object]]:
    """Fetch direct JPEG members of a Wikimedia Commons category."""
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    params: dict[str, object] = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": f"Category:{category}",
        "gcmtype": "file",
        "gcmnamespace": 6,
        "gcmlimit": "max",
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": 1024,
        "format": "json",
        "formatversion": 2,
    }
    output: list[dict[str, object]] = []
    while True:
        response = request_with_retry(
            COMMONS_API,
            params=params,
            headers=COMMONS_HEADERS,
            timeout=90,
        )
        response.raise_for_status()
        payload = response.json()
        for page in payload.get("query", {}).get("pages", []):
            candidate = commons_candidate(page)
            if candidate is not None:
                output.append(candidate)
        continuation = payload.get("continue")
        if not continuation:
            break
        params.update(continuation)
        time.sleep(0.2)
    unique = {str(item["image_id"]): item for item in output}
    candidates = list(unique.values())
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    return candidates


def resolve_classes(descriptions: pd.DataFrame) -> dict[str, str]:
    """Resolve and validate the six fixed aliases against Open Images metadata."""
    by_name = dict(zip(descriptions["DisplayName"], descriptions["LabelName"]))
    resolved: dict[str, str] = {}
    for spec in CLASS_SPECS:
        mid = by_name.get(spec.open_images_name)
        if mid != spec.mid:
            raise ValueError(
                f"Open Images class mismatch for {spec.name}: expected {spec.mid}, got {mid}"
            )
        resolved[spec.name] = mid
    return resolved


def assign_splits(rows: pd.DataFrame, seed: int = 17) -> pd.DataFrame:
    """Assign 70/15/15 class-stratified splits by unique source image ID."""
    pieces: list[pd.DataFrame] = []
    for label, group in rows.groupby("label", sort=True):
        group = group.drop_duplicates("image_id").copy()
        order = sorted(
            group.image_id.tolist(),
            key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest(),
        )
        count = len(order)
        train_end = int(count * 0.70)
        val_end = train_end + int(count * 0.15)
        split_by_id = {
            image_id: "train" if index < train_end else "val" if index < val_end else "test"
            for index, image_id in enumerate(order)
        }
        group["split"] = group.image_id.map(split_by_id)
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True) if pieces else rows.assign(split=pd.Series(dtype=str))


def crop_box(
    width: int,
    height: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    padding: float = 0.08,
) -> tuple[int, int, int, int]:
    box_width = max(1.0, (xmax - xmin) * width)
    box_height = max(1.0, (ymax - ymin) * height)
    xpad, ypad = box_width * padding, box_height * padding
    x0 = max(0, int(np.floor(xmin * width - xpad)))
    y0 = max(0, int(np.floor(ymin * height - ypad)))
    x1 = min(width, int(np.ceil(xmax * width + xpad)))
    y1 = min(height, int(np.ceil(ymax * height + ypad)))
    return x0, y0, x1, y1


def download_file(url: str, destination: Path, timeout: int = 180) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    with request_with_retry(
        url,
        stream=True,
        timeout=timeout,
        headers=COMMONS_HEADERS,
    ) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temporary.replace(destination)
    return destination


def metadata_paths(root: Path) -> dict[str, Path]:
    metadata = root / "metadata"
    return {
        "classes": metadata / "oidv7-class-descriptions-boxable.csv",
        "validation": metadata / "validation-annotations-bbox.csv",
        "test": metadata / "test-annotations-bbox.csv",
    }


def ensure_metadata(root: Path) -> dict[str, Path]:
    paths = metadata_paths(root)
    download_file(CLASS_DESCRIPTION_URL, paths["classes"])
    for split, url in BBOX_URLS.items():
        download_file(url, paths[split], timeout=300)
    return paths


def candidate_rows(root: Path) -> pd.DataFrame:
    paths = ensure_metadata(root)
    descriptions = pd.read_csv(paths["classes"])
    resolved = resolve_classes(descriptions)
    by_mid = {mid: label for label, mid in resolved.items()}
    columns = [
        "ImageID",
        "LabelName",
        "XMin",
        "XMax",
        "YMin",
        "YMax",
        "IsOccluded",
        "IsTruncated",
        "IsGroupOf",
        "IsDepiction",
        "IsInside",
    ]
    frames: list[pd.DataFrame] = []
    for source_split in ("validation", "test"):
        frame = pd.read_csv(paths[source_split], usecols=columns)
        frame = frame[frame.LabelName.isin(by_mid)].copy()
        frame["label"] = frame.LabelName.map(by_mid)
        frame["source_split"] = source_split
        frame["area"] = (frame.XMax - frame.XMin) * (frame.YMax - frame.YMin)
        frame = frame[
            (frame.IsGroupOf == 0)
            & (frame.IsDepiction == 0)
            & (frame.IsInside == 0)
            & (frame.area >= 0.015)
        ]
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.sort_values("area", ascending=False).drop_duplicates(["ImageID", "label"])
    # One source photograph contributes to one class only, preventing class
    # contamination and guaranteeing source-level split disjointness.
    rows = rows.sort_values("area", ascending=False).drop_duplicates("ImageID")
    return rows.rename(columns={"ImageID": "image_id"}).reset_index(drop=True)


def command_probe(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    counts: dict[str, int] = {}
    for spec in CLASS_SPECS:
        cache_name = spec.commons_category.lower().replace(" ", "-") + ".json"
        candidates = commons_candidates(
            spec.commons_category, root / "metadata" / "commons" / cache_name
        )
        counts[spec.name] = len(candidates)
    payload = {
        "source": "Wikimedia Commons direct-category JPEG camera photographs",
        "classes": [asdict(spec) for spec in CLASS_SPECS],
        "candidate_images": counts,
    }
    (root / "probe.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "probe.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    missing = [label for label, count in counts.items() if count == 0]
    if missing:
        raise RuntimeError(f"No JPEG candidates for: {', '.join(missing)}")
    print("PROBE_OK")


def _download_image(source_split: str, image_id: str, destination: Path) -> bool:
    try:
        download_file(IMAGE_URL.format(source_split=source_split, image_id=image_id), destination, 60)
        with Image.open(destination) as image:
            image.verify()
        return True
    except Exception as error:
        destination.unlink(missing_ok=True)
        print(f"  skip {source_split}/{image_id}: {error}")
        return False


def command_download(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    rng = np.random.default_rng(args.seed)
    label_to_index = {spec.name: index for index, spec in enumerate(CLASS_SPECS)}
    records: list[dict[str, object]] = []
    for spec in CLASS_SPECS:
        cache_name = spec.commons_category.lower().replace(" ", "-") + ".json"
        candidates = commons_candidates(
            spec.commons_category, root / "metadata" / "commons" / cache_name
        )
        candidates = [candidates[index] for index in rng.permutation(len(candidates))]
        print(
            f"[{spec.name}] Commons category={spec.commons_category!r} "
            f"camera-JPEG candidates={len(candidates)} target={args.max_per_class}"
        )
        accepted = 0
        for candidate in candidates:
            if accepted >= args.max_per_class:
                break
            image_id = str(candidate["image_id"])
            source_path = root / "source" / "commons" / f"{image_id}.jpg"
            if not source_path.exists():
                try:
                    download_file(str(candidate["download_url"]), source_path, timeout=90)
                except Exception as error:
                    source_path.unlink(missing_ok=True)
                    print(f"  skip {image_id}: {error}")
                    continue
            try:
                with Image.open(source_path) as original:
                    rgb = original.convert("RGB")
                    if rgb.width < 128 or rgb.height < 128:
                        continue
                    destination = root / "images" / spec.name / f"{image_id}.jpg"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    rgb.save(destination, quality=94)
            except Exception as error:
                print(f"  bad image {source_path}: {error}")
                source_path.unlink(missing_ok=True)
                continue
            records.append(
                {
                    "image_id": image_id,
                    "source_split": "commons",
                    "label": spec.name,
                    "label_idx": label_to_index[spec.name],
                    "image": str(destination.resolve()),
                    "pseudo_depth": str(
                        (root / "pseudo-depth" / spec.name / f"{image_id}.png").resolve()
                    ),
                    "source_url": str(candidate["source_url"]),
                    "download_url": str(candidate["download_url"]),
                    "license": str(candidate["license"]),
                    "artist": str(candidate["artist"]),
                    "title": str(candidate["title"]),
                }
            )
            accepted += 1
        print(f"  accepted={accepted}")
    manifest = assign_splits(pd.DataFrame(records), seed=args.seed)
    if manifest.empty:
        raise RuntimeError("No images were downloaded")
    manifest.to_csv(root / "manifest.csv", index=False)
    summary = manifest.groupby(["label", "split"]).size().unstack(fill_value=0)
    print(summary.to_string())
    print(f"Manifest: {root / 'manifest.csv'} ({len(manifest)} crops)")


def load_depth_model(device: torch.device) -> DepthAnythingV2:
    spec = MODEL_SPECS["small"]
    model = DepthAnythingV2(
        encoder=spec["encoder"], features=spec["features"], out_channels=spec["out_channels"]
    )
    checkpoint = TRIAL1_ROOT / "_models" / spec["file"]
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing Depth Anything weights: {checkpoint}")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model.to(device).eval()


def command_depth(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_depth_model(device)
    written, skipped = 0, 0
    with torch.no_grad():
        for row in manifest.itertuples(index=False):
            destination = Path(row.pseudo_depth)
            if destination.exists():
                skipped += 1
                continue
            bgr = cv2.imread(row.image)
            if bgr is None:
                raise ValueError(f"Unreadable crop: {row.image}")
            depth = model.infer_image(bgr, input_size=336)
            low, high = float(depth.min()), float(depth.max())
            normalized = ((depth - low) / (high - low + 1e-8) * 65535.0).astype(np.uint16)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), normalized):
                raise OSError(f"Could not write {destination}")
            written += 1
            if written % 50 == 0:
                print(f"  depth {written}/{len(manifest)}")
    print(f"Depth maps: wrote={written}, existing={skipped}, total={len(manifest)}")


def _depth_tensor(path: str, transform: T.Compose) -> torch.Tensor:
    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError(f"Unreadable pseudo-depth: {path}")
    depth = depth.astype(np.float32)
    low, high = float(depth.min()), float(depth.max())
    normalized = (depth - low) / (high - low + 1e-8)
    gray = Image.fromarray((normalized * 255).astype(np.uint8))
    return transform(Image.merge("RGB", (gray, gray, gray)))


class CameraDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, image_size: int = 224):
        self.rows = manifest[manifest.split == split].reset_index(drop=True)
        if split == "train":
            self.rgb_transform = T.Compose(
                [
                    T.Resize((image_size, image_size)),
                    # Keep RGB and its frozen pseudo-depth spatially aligned;
                    # only photometric RGB augmentation is applied.
                    T.ColorJitter(0.25, 0.25, 0.2, 0.05),
                    T.ToTensor(),
                    T.Normalize(MEAN, STD),
                ]
            )
        else:
            self.rgb_transform = T.Compose(
                [T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(MEAN, STD)]
            )
        self.depth_transform = T.Compose(
            [T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(MEAN, STD)]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, str]:
        row = self.rows.iloc[index]
        rgb = self.rgb_transform(Image.open(row.image).convert("RGB"))
        depth = _depth_tensor(row.pseudo_depth, self.depth_transform)
        return rgb, depth, int(row.label_idx), str(row.image_id)


def build_demo_model(mode: str, class_count: int, device: torch.device) -> nn.Module:
    _, classifier = build_models()
    use_depth = mode == "rgb_depth"
    model = classifier(class_count, "scalar", use_depth)
    source = (
        TRIAL1_ROOT / "checkpoints" / "trial1_small" / "E4_scalar-gate" / "seed0" / "best.pt"
        if use_depth
        else TRIAL1_ROOT / "checkpoints" / "trial1_small" / "E1_rgb-only" / "seed0" / "best.pt"
    )
    source_state = torch.load(source, map_location="cpu")["net"]
    reusable = {key: value for key, value in source_state.items() if not key.startswith("fc.")}
    missing, unexpected = model.load_state_dict(reusable, strict=False)
    if set(missing) != {"fc.weight", "fc.bias"} or unexpected:
        raise RuntimeError(f"Unexpected transfer keys: missing={missing}, unexpected={unexpected}")
    return model.to(device)


def set_trainable(model: nn.Module, tune: str) -> None:
    """Choose a small-data-safe linear probe or full-network fine-tuning."""
    for parameter in model.parameters():
        parameter.requires_grad = tune == "all"
    if tune == "head":
        for parameter in model.fc.parameters():
            parameter.requires_grad = True


def _predict_logits(model: nn.Module, mode: str, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    return model(rgb, depth)[0] if mode == "rgb_depth" else model.fc(model.rgb(rgb))


def command_train(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    class_count = len(CLASS_SPECS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for mode in ("rgb_only", "rgb_depth"):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        train_set = CameraDataset(manifest, "train", args.image_size)
        val_set = CameraDataset(manifest, "val", args.image_size)
        train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False, num_workers=0)
        model = build_demo_model(mode, class_count, device)
        set_trainable(model, args.tune)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        best_f1, wait = -1.0, 0
        output_dir = root / "checkpoints" / mode
        output_dir.mkdir(parents=True, exist_ok=True)
        history: list[dict[str, float | int | str]] = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            if args.tune == "head":
                model.rgb.eval()
                if mode == "rgb_depth":
                    model.dep.eval()
                    model.gate.eval()
            total_loss = 0.0
            started = time.time()
            for rgb, depth, labels, _ in train_loader:
                rgb, depth, labels = rgb.to(device), depth.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = _predict_logits(model, mode, rgb, depth)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(labels)
            model.eval()
            predictions, targets = [], []
            with torch.no_grad():
                for rgb, depth, labels, _ in val_loader:
                    logits = _predict_logits(model, mode, rgb.to(device), depth.to(device))
                    predictions.extend(logits.argmax(1).cpu().tolist())
                    targets.extend(labels.tolist())
            macro_f1 = f1_score(targets, predictions, average="macro", zero_division=0)
            accuracy = accuracy_score(targets, predictions)
            row = {
                "mode": mode,
                "epoch": epoch,
                "train_loss": total_loss / max(1, len(train_set)),
                "val_accuracy": accuracy,
                "val_macro_f1": macro_f1,
                "seconds": time.time() - started,
            }
            history.append(row)
            print(
                f"[{mode}] epoch {epoch}: loss={row['train_loss']:.4f} "
                f"val_acc={accuracy:.4f} val_macroF1={macro_f1:.4f}"
            )
            torch.save(
                {
                    "mode": mode,
                    "epoch": epoch,
                    "net": model.state_dict(),
                    "class_count": class_count,
                    "tune": args.tune,
                },
                output_dir / "last.pt",
            )
            if macro_f1 > best_f1:
                best_f1, wait = macro_f1, 0
                torch.save(
                    {
                        "mode": mode,
                        "epoch": epoch,
                        "net": model.state_dict(),
                        "class_count": class_count,
                        "tune": args.tune,
                        "best_val_macro_f1": macro_f1,
                    },
                    output_dir / "best.pt",
                )
            else:
                wait += 1
                if wait >= args.patience:
                    break
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)


def load_demo_checkpoint(root: Path, mode: str, device: torch.device) -> nn.Module:
    checkpoint_path = root / "checkpoints" / mode / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_demo_model(mode, int(checkpoint["class_count"]), device)
    model.load_state_dict(checkpoint["net"])
    return model.eval()


def command_evaluate(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    test_set = CameraDataset(manifest, "test", args.image_size)
    test_loader = DataLoader(test_set, batch_size=args.batch, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    for mode in ("rgb_only", "rgb_depth"):
        model = load_demo_checkpoint(root, mode, device)
        predictions, targets, image_ids = [], [], []
        with torch.no_grad():
            for rgb, depth, labels, ids in test_loader:
                logits = _predict_logits(model, mode, rgb.to(device), depth.to(device))
                predictions.extend(logits.argmax(1).cpu().tolist())
                targets.extend(labels.tolist())
                image_ids.extend(ids)
        metric_rows.append(
            {
                "model": mode,
                "n": len(targets),
                "accuracy": accuracy_score(targets, predictions),
                "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
            }
        )
        for image_id, target, prediction in zip(image_ids, targets, predictions):
            prediction_rows.append(
                {
                    "image_id": image_id,
                    "model": mode,
                    "true_idx": target,
                    "true_label": CLASS_SPECS[target].name,
                    "pred_idx": prediction,
                    "pred_label": CLASS_SPECS[prediction].name,
                    "correct": int(target == prediction),
                }
            )
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(results_dir / "metrics.csv", index=False)
    predictions.to_csv(results_dir / "predictions.csv", index=False)
    per_class = (
        predictions.groupby(["model", "true_label"], as_index=False)
        .agg(n=("correct", "size"), accuracy=("correct", "mean"))
        .sort_values(["model", "true_label"])
    )
    per_class.to_csv(results_dir / "per_class.csv", index=False)
    pivot = predictions.pivot(index="image_id", columns="model", values="correct")
    comparison = {
        "rgb_only_accuracy": float(metrics.loc[metrics.model == "rgb_only", "accuracy"].iloc[0]),
        "rgb_depth_accuracy": float(metrics.loc[metrics.model == "rgb_depth", "accuracy"].iloc[0]),
        "accuracy_delta": float(
            metrics.loc[metrics.model == "rgb_depth", "accuracy"].iloc[0]
            - metrics.loc[metrics.model == "rgb_only", "accuracy"].iloc[0]
        ),
        "rgb_only_macro_f1": float(metrics.loc[metrics.model == "rgb_only", "macro_f1"].iloc[0]),
        "rgb_depth_macro_f1": float(metrics.loc[metrics.model == "rgb_depth", "macro_f1"].iloc[0]),
        "paired_both_correct": int(((pivot.rgb_only == 1) & (pivot.rgb_depth == 1)).sum()),
        "paired_depth_only_correct": int(((pivot.rgb_only == 0) & (pivot.rgb_depth == 1)).sum()),
        "paired_rgb_only_correct": int(((pivot.rgb_only == 1) & (pivot.rgb_depth == 0)).sum()),
        "paired_both_wrong": int(((pivot.rgb_only == 0) & (pivot.rgb_depth == 0)).sum()),
    }
    (results_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    positions = np.arange(len(metrics))
    width = 0.34
    axis.bar(positions - width / 2, metrics.accuracy, width, label="Accuracy")
    axis.bar(positions + width / 2, metrics.macro_f1, width, label="Macro-F1")
    axis.set_xticks(positions, ["RGB only", "RGB + pseudo-depth"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Held-out camera-photo classification")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", padding=3)
    figure.tight_layout()
    figure.savefig(results_dir / "comparison.png", dpi=160)
    plt.close(figure)
    delta = comparison["accuracy_delta"]
    outcome = "improved" if delta > 0 else "matched" if delta == 0 else "decreased"
    (results_dir / "RESULTS.md").write_text(
        "# Six-class camera-domain experiment\n\n"
        "| Model | Accuracy | Macro-F1 | Test images |\n"
        "|---|---:|---:|---:|\n"
        + "\n".join(
            f"| {row.model} | {row.accuracy:.3f} | {row.macro_f1:.3f} | {int(row.n)} |"
            for row in metrics.itertuples(index=False)
        )
        + f"\n\nPseudo-depth {outcome} held-out accuracy by {delta:+.3f}.\n"
        "This is a separate camera-domain experiment and does not replace the trial-1 paper results.\n",
        encoding="utf-8",
    )
    print(metrics.to_string(index=False))
    print(json.dumps(comparison, indent=2))


def command_predict(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    image_path = args.image.expanduser().resolve()
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Unreadable image: {image_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = T.Compose(
        [T.Resize((args.image_size, args.image_size)), T.ToTensor(), T.Normalize(MEAN, STD)]
    )
    rgb = transform(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
    depth_model = load_depth_model(device)
    with torch.no_grad():
        depth = depth_model.infer_image(bgr, input_size=336)
    low, high = float(depth.min()), float(depth.max())
    depth_u8 = ((depth - low) / (high - low + 1e-8) * 255.0).astype(np.uint8)
    gray = Image.fromarray(depth_u8)
    depth_tensor = transform(Image.merge("RGB", (gray, gray, gray))).unsqueeze(0).to(device)
    output: dict[str, object] = {"image": str(image_path), "models": {}}
    for mode in ("rgb_only", "rgb_depth"):
        model = load_demo_checkpoint(root, mode, device)
        with torch.no_grad():
            probabilities = torch.softmax(_predict_logits(model, mode, rgb, depth_tensor), dim=1)[0]
        indices = probabilities.argsort(descending=True)[: args.top_k].cpu().tolist()
        output["models"][mode] = {
            "label": CLASS_SPECS[indices[0]].name,
            "confidence": round(float(probabilities[indices[0]].item()), 6),
            "top": [
                {
                    "label": CLASS_SPECS[index].name,
                    "confidence": round(float(probabilities[index].item()), 6),
                }
                for index in indices
            ],
        }
    if args.json:
        print(json.dumps(output, indent=2))
    else:
        print(f"Image: {image_path}")
        for mode, result in output["models"].items():
            print(f"{mode}: {result['label']} ({result['confidence']:.1%})")
            for item in result["top"]:
                print(f"  {item['label']:<18} {item['confidence']:.1%}")


def command_verify_data(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest_path = root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_csv(manifest_path)
    required = {spec.name for spec in CLASS_SPECS}
    if set(manifest.label) != required:
        raise AssertionError(f"Class mismatch: {set(manifest.label)} != {required}")
    if set(manifest.split) != {"train", "val", "test"}:
        raise AssertionError("All three splits are required")
    duplicates = manifest.groupby("image_id").split.nunique()
    if int((duplicates > 1).sum()):
        raise AssertionError("A source image occurs in multiple splits")
    counts = manifest.groupby(["label", "split"]).size().unstack(fill_value=0)
    if (counts == 0).any().any():
        raise AssertionError(f"Empty class/split cells:\n{counts}")
    for path in manifest.image:
        with Image.open(path) as image:
            image.verify()
    print(counts.to_string())
    print("DATA_VERIFY_OK")


def command_verify_checkpoints(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    trial1 = (TRIAL1_ROOT / "checkpoints" / "trial1_small").resolve()
    for mode in ("rgb_only", "rgb_depth"):
        path = (root / "checkpoints" / mode / "best.pt").resolve()
        if trial1 in path.parents:
            raise AssertionError("Camera checkpoint must not overwrite trial-1")
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("mode") != mode or int(checkpoint.get("class_count", 0)) != len(CLASS_SPECS):
            raise AssertionError(f"Invalid checkpoint metadata: {path}")
        state = checkpoint.get("net")
        if not state or state["fc.weight"].shape[0] != len(CLASS_SPECS):
            raise AssertionError(f"Invalid state dict: {path}")
    print("CHECKPOINT_VERIFY_OK")


def command_verify_results(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    metrics = pd.read_csv(root / "results" / "metrics.csv")
    predictions = pd.read_csv(root / "results" / "predictions.csv")
    if set(metrics.model) != {"rgb_only", "rgb_depth"}:
        raise AssertionError("Missing model metrics")
    counts = predictions.groupby("model").image_id.nunique()
    if counts.nunique() != 1:
        raise AssertionError("Models were not evaluated on identical test image counts")
    ids = {mode: set(group.image_id) for mode, group in predictions.groupby("model")}
    if ids["rgb_only"] != ids["rgb_depth"]:
        raise AssertionError("Paired test image IDs differ")
    comparison = json.loads((root / "results" / "comparison.json").read_text())
    required = {
        "rgb_only_accuracy",
        "rgb_depth_accuracy",
        "accuracy_delta",
        "rgb_only_macro_f1",
        "rgb_depth_macro_f1",
    }
    if not required.issubset(comparison):
        raise AssertionError("Comparison file is incomplete")
    for artifact in ("per_class.csv", "comparison.png", "RESULTS.md"):
        path = root / "results" / artifact
        if not path.exists() or path.stat().st_size == 0:
            raise AssertionError(f"Missing result artifact: {path}")
    print(metrics.to_string(index=False))
    print("RESULTS_VERIFY_OK")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_root(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--root", type=Path, default=TRIAL1_ROOT / "camera-demo")

    probe = subparsers.add_parser("probe", help="Check class availability and candidate counts")
    add_root(probe)
    probe.set_defaults(func=command_probe)

    download = subparsers.add_parser("download", help="Download and crop camera-real images")
    add_root(download)
    download.add_argument("--max-per-class", type=int, default=120)
    download.add_argument("--padding", type=float, default=0.08)
    download.add_argument("--seed", type=int, default=17)
    download.set_defaults(func=command_download)

    depth = subparsers.add_parser("depth", help="Generate offline pseudo-depth maps")
    add_root(depth)
    depth.set_defaults(func=command_depth)

    train = subparsers.add_parser("train", help="Fine-tune RGB-only and RGB+depth models")
    add_root(train)
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--patience", type=int, default=3)
    train.add_argument("--batch", type=int, default=24)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument(
        "--tune",
        choices=("head", "all"),
        default="head",
        help="head is recommended for this small dataset; all fine-tunes both ResNet trunks",
    )
    train.add_argument("--image-size", type=int, default=224)
    train.add_argument("--seed", type=int, default=17)
    train.set_defaults(func=command_train)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate both models on paired test images")
    add_root(evaluate)
    evaluate.add_argument("--batch", type=int, default=32)
    evaluate.add_argument("--image-size", type=int, default=224)
    evaluate.set_defaults(func=command_evaluate)

    predict = subparsers.add_parser("predict", help="Run both camera-domain models on one image")
    add_root(predict)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--image-size", type=int, default=224)
    predict.add_argument("--top-k", type=int, default=5)
    predict.add_argument("--json", action="store_true")
    predict.set_defaults(func=command_predict)

    verify_data = subparsers.add_parser("verify-data")
    add_root(verify_data)
    verify_data.set_defaults(func=command_verify_data)

    verify_checkpoints = subparsers.add_parser("verify-checkpoints")
    add_root(verify_checkpoints)
    verify_checkpoints.set_defaults(func=command_verify_checkpoints)

    verify_results = subparsers.add_parser("verify-results")
    add_root(verify_results)
    verify_results.set_defaults(func=command_verify_results)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
