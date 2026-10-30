"""Robust six-class camera classifier using CLIP and pseudo-depth.

The training path fits two linear probes over frozen CLIP ViT-B/32 features:
one using RGB and one using concatenated RGB and Depth Anything V2 features.
Regularization is selected on validation images only, after which each probe
is refit on train plus validation. Held-out test images and external camera
captures are never used for tuning.

Older zero-shot experiment artifacts remain loadable for reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("XFORMERS_FORCE_DISABLE_TRITON", "1")

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from camera_demo import (
    CLASS_SPECS,
    _download_image,
    assign_splits,
    candidate_rows,
    crop_box,
    load_depth_model,
)


PROJECT_ROOT = Path(__file__).resolve().parent
CLASSES = (
    "stapler",
    "pen",
    "water_bottle",
    "computer_mouse",
    "scissors",
    "cell_phone",
)
DISPLAY_NAMES = {
    "stapler": "stapler",
    "pen": "ink pen",
    "water_bottle": "water bottle",
    "computer_mouse": "computer mouse",
    "scissors": "scissors",
    "cell_phone": "mobile phone",
}
RGB_PROMPTS = (
    "a photograph of a {}",
    "a close-up photograph of a {}",
    "an everyday {} on a table",
    "a camera photo containing one {}",
)
DEPTH_PROMPTS = (
    "a depth map showing the shape of a {}",
    "a grayscale depth image of a {}",
    "the three-dimensional silhouette of a {}",
)
DEFAULT_ROOT = PROJECT_ROOT / "run-local" / "camera-robust"
SOURCE_ROOT = PROJECT_ROOT / "run-local" / "camera-demo"
YOLO_WEIGHTS = PROJECT_ROOT / "yolov8x-worldv2.pt"
CLIP_CACHE = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"


def fuse_logits(rgb_logits: np.ndarray, depth_logits: np.ndarray, depth_weight: float) -> np.ndarray:
    return rgb_logits + depth_weight * depth_logits


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def route_by_confidence(
    probe_probabilities: np.ndarray, zero_shot_probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Route each image to the classifier with the higher top probability."""
    use_zero_shot = zero_shot_probabilities.max(axis=1) > probe_probabilities.max(axis=1)
    routed = np.where(use_zero_shot[:, None], zero_shot_probabilities, probe_probabilities)
    routes = np.where(use_zero_shot, "zero_shot", "linear_probe")
    return routed, routes


def build_feature_sets(
    crop_rgb_features: np.ndarray,
    global_rgb_features: np.ndarray,
    depth_features: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build comparable multi-view RGB and RGB+depth feature matrices."""
    rgb = np.concatenate([crop_rgb_features, global_rgb_features], axis=1)
    return {
        "rgb_only": rgb,
        "rgb_depth": np.concatenate([rgb, depth_features], axis=1),
    }


def assert_external_is_unseen(manifest: pd.DataFrame, image_path: Path) -> None:
    external = str(image_path.resolve()).lower()
    known = {str(Path(path).resolve()).lower() for path in manifest.image}
    if external in known:
        raise AssertionError("External image appears in the training or evaluation manifest")


def _hash_order(path: Path, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{path.name}".encode()).hexdigest()


def command_prepare(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    source_root = args.source_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    label_to_index = {label: index for index, label in enumerate(CLASSES)}
    open_images = candidate_rows(SOURCE_ROOT)
    records: list[dict[str, object]] = []

    for label in CLASSES:
        destination_dir = root / "images" / label
        destination_dir.mkdir(parents=True, exist_ok=True)
        commons_files = sorted(
            (source_root / "images" / label).glob("*.jpg"),
            key=lambda path: _hash_order(path, args.seed),
        )
        selected = commons_files[: args.target_per_class]
        for source in selected:
            destination = destination_dir / f"commons_{source.name}"
            if not destination.exists():
                shutil.copy2(source, destination)
            records.append(
                {
                    "image_id": f"commons-{source.stem}",
                    "source": "Wikimedia Commons",
                    "label": label,
                    "label_idx": label_to_index[label],
                    "image": str(destination.resolve()),
                }
            )

        needed = args.target_per_class - len(selected)
        if needed > 0:
            candidates = open_images[open_images.label == label].copy()
            candidates["order"] = candidates.image_id.map(
                lambda image_id: hashlib.sha256(f"{args.seed}:{image_id}".encode()).hexdigest()
            )
            candidates = candidates.sort_values("order")
            accepted = 0
            for row in candidates.itertuples(index=False):
                if accepted >= needed:
                    break
                source_path = root / "source" / "open-images" / row.source_split / f"{row.image_id}.jpg"
                if not source_path.exists() and not _download_image(
                    row.source_split, row.image_id, source_path
                ):
                    continue
                try:
                    with Image.open(source_path) as image:
                        rgb = image.convert("RGB")
                        box = crop_box(
                            rgb.width,
                            rgb.height,
                            float(row.XMin),
                            float(row.XMax),
                            float(row.YMin),
                            float(row.YMax),
                            padding=0.10,
                        )
                        crop = rgb.crop(box)
                        if crop.width < 32 or crop.height < 32:
                            continue
                        destination = destination_dir / f"openimages_{row.source_split}_{row.image_id}.jpg"
                        crop.save(destination, quality=95)
                except Exception:
                    continue
                records.append(
                    {
                        "image_id": f"openimages-{row.source_split}-{row.image_id}",
                        "source": "Open Images",
                        "label": label,
                        "label_idx": label_to_index[label],
                        "image": str(destination.resolve()),
                    }
                )
                accepted += 1
        count = sum(record["label"] == label for record in records)
        print(f"{label}: {count}/{args.target_per_class}")

    manifest = assign_splits(pd.DataFrame(records), seed=args.seed)
    manifest["localized_image"] = manifest.apply(
        lambda row: str((root / "localized" / row.label / f"{row.image_id}.jpg").resolve()), axis=1
    )
    manifest["pseudo_depth"] = manifest.apply(
        lambda row: str((root / "pseudo-depth" / row.label / f"{row.image_id}.png").resolve()), axis=1
    )
    manifest.to_csv(root / "manifest.csv", index=False)
    print(manifest.groupby(["label", "split"]).size().unstack(fill_value=0).to_string())


def load_localizer():
    from ultralytics import YOLOWorld

    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(YOLO_WEIGHTS)
    model = YOLOWorld(str(YOLO_WEIGHTS))
    model.set_classes([DISPLAY_NAMES[label] for label in CLASSES])
    return model


def localize_bgr(model, bgr: np.ndarray, expected_label: str | None = None) -> np.ndarray:
    result = model.predict(bgr, conf=0.01, verbose=False)[0]
    if len(result.boxes) == 0:
        return bgr
    candidates = list(result.boxes)
    if expected_label is not None:
        display = DISPLAY_NAMES[expected_label]
        matching = [box for box in candidates if model.names[int(box.cls)] == display]
        if matching:
            candidates = matching
    box = max(candidates, key=lambda value: float(value.conf))
    x0, y0, x1, y1 = [float(value) for value in box.xyxy[0]]
    height, width = bgr.shape[:2]
    xpad, ypad = (x1 - x0) * 0.12, (y1 - y0) * 0.12
    x0, y0 = max(0, int(x0 - xpad)), max(0, int(y0 - ypad))
    x1, y1 = min(width, int(x1 + xpad)), min(height, int(y1 + ypad))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return bgr
    return bgr[y0:y1, x0:x1]


def command_localize(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    model = load_localizer()
    for index, row in manifest.iterrows():
        destination = Path(row.localized_image)
        if destination.exists():
            continue
        bgr = cv2.imread(row.image)
        if bgr is None:
            raise ValueError(f"Unreadable image: {row.image}")
        # Never use the ground-truth class to choose a detection. Test labels
        # are unavailable in deployment and would leak the answer into crops.
        crop = localize_bgr(model, bgr)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), crop):
            raise OSError(destination)
        if (index + 1) % 25 == 0:
            print(f"localized {index + 1}/{len(manifest)}")
    print(f"localized {len(manifest)} images")


def command_depth(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_depth_model(device)
    written = 0
    with torch.no_grad():
        for row in manifest.itertuples(index=False):
            destination = Path(row.pseudo_depth)
            if destination.exists():
                continue
            source = row.localized_image if Path(row.localized_image).exists() else row.image
            bgr = cv2.imread(source)
            if bgr is None:
                raise ValueError(source)
            depth = model.infer_image(bgr, input_size=336)
            low, high = float(depth.min()), float(depth.max())
            depth = ((depth - low) / (high - low + 1e-8) * 255.0).astype(np.uint8)
            destination.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(destination), depth)
            written += 1
    print(f"depth maps written: {written}")


def load_clip_model(device: str):
    import clip

    if not CLIP_CACHE.exists():
        raise FileNotFoundError(f"Missing CLIP weights: {CLIP_CACHE}")
    return clip.load("ViT-B/32", device=device)


def prompt_features(model, device: str, templates: tuple[str, ...]) -> torch.Tensor:
    import clip

    class_features = []
    with torch.no_grad():
        for label in CLASSES:
            prompts = [template.format(DISPLAY_NAMES[label]) for template in templates]
            text = model.encode_text(clip.tokenize(prompts).to(device))
            text = text / text.norm(dim=-1, keepdim=True)
            text = text.mean(dim=0)
            class_features.append(text / text.norm())
    return torch.stack(class_features)


def encode_image(model, preprocess, device: str, path: Path) -> torch.Tensor:
    image = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        feature = model.encode_image(image)
        return feature / feature.norm(dim=-1, keepdim=True)


def command_embed(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_clip_model(device)
    rgb_text = prompt_features(model, device, RGB_PROMPTS)
    depth_text = prompt_features(model, device, DEPTH_PROMPTS)
    rgb_features, global_rgb_features, depth_features = [], [], []
    rgb_logits, depth_logits = [], []
    for index, row in manifest.iterrows():
        rgb_path = Path(row.localized_image) if Path(row.localized_image).exists() else Path(row.image)
        rgb_feature = encode_image(model, preprocess, device, rgb_path)
        global_rgb_feature = encode_image(model, preprocess, device, Path(row.image))
        depth_feature = encode_image(model, preprocess, device, Path(row.pseudo_depth))
        rgb_features.append(rgb_feature.float().cpu().numpy()[0])
        global_rgb_features.append(global_rgb_feature.float().cpu().numpy()[0])
        depth_features.append(depth_feature.float().cpu().numpy()[0])
        rgb_logits.append((100.0 * rgb_feature @ rgb_text.T).cpu().numpy()[0])
        depth_logits.append((100.0 * depth_feature @ depth_text.T).cpu().numpy()[0])
        if (index + 1) % 25 == 0:
            print(f"embedded {index + 1}/{len(manifest)}")
    np.savez_compressed(
        root / "embeddings.npz",
        image_id=manifest.image_id.to_numpy(str),
        split=manifest.split.to_numpy(str),
        y=manifest.label_idx.to_numpy(np.int64),
        rgb_features=np.asarray(rgb_features, dtype=np.float32),
        global_rgb_features=np.asarray(global_rgb_features, dtype=np.float32),
        depth_features=np.asarray(depth_features, dtype=np.float32),
        rgb_logits=np.asarray(rgb_logits, dtype=np.float32),
        depth_logits=np.asarray(depth_logits, dtype=np.float32),
    )


def _metrics(y: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    predictions = logits.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
    }


def _prediction_metrics(y: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
    }


def fit_probe_with_validation(
    features: np.ndarray,
    targets: np.ndarray,
    splits: np.ndarray,
    *,
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> tuple[LogisticRegression, pd.DataFrame]:
    """Select probe regularization on validation, then refit on train+val."""
    train = splits == "train"
    val = splits == "val"
    if not train.any() or not val.any():
        raise ValueError("Both train and validation examples are required")
    rows: list[dict[str, float]] = []
    for c_value in c_values:
        candidate = LogisticRegression(C=c_value, max_iter=2000, solver="liblinear", random_state=29)
        candidate.fit(features[train], targets[train])
        metrics = _prediction_metrics(targets[val], candidate.predict(features[val]))
        rows.append({"C": float(c_value), **metrics})
    selection = pd.DataFrame(rows).sort_values(
        ["accuracy", "macro_f1", "C"], ascending=[False, False, True]
    ).reset_index(drop=True)
    best_c = float(selection.iloc[0]["C"])
    final = LogisticRegression(C=best_c, max_iter=2000, solver="liblinear", random_state=29)
    train_val = train | val
    final.fit(features[train_val], targets[train_val])
    return final, selection


def command_fit(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    data = np.load(root / "embeddings.npz")
    test = data["split"] == "test"
    feature_sets = build_feature_sets(
        data["rgb_features"], data["global_rgb_features"], data["depth_features"]
    )
    val = data["split"] == "val"
    depth_weight_rows = []
    for depth_weight in (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0):
        predictions = fuse_logits(
            data["rgb_logits"][val], data["depth_logits"][val], depth_weight
        ).argmax(axis=1)
        depth_weight_rows.append(
            {
                "depth_weight": depth_weight,
                **_prediction_metrics(data["y"][val], predictions),
            }
        )
    depth_weight_selection = pd.DataFrame(depth_weight_rows).sort_values(
        ["accuracy", "macro_f1", "depth_weight"], ascending=[False, False, True]
    ).reset_index(drop=True)
    selected_depth_weight = float(depth_weight_selection.iloc[0].depth_weight)
    models: dict[str, LogisticRegression] = {}
    selections: list[pd.DataFrame] = []
    routed_metrics_rows: list[dict[str, object]] = []
    raw_metrics_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    routed_prediction_rows: list[dict[str, object]] = []
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for model_name, features in feature_sets.items():
        model, selection = fit_probe_with_validation(features, data["y"], data["split"])
        models[model_name] = model
        selection.insert(0, "model", model_name)
        selections.append(selection)
        joblib.dump(model, models_dir / f"{model_name}.joblib")
        raw_predictions = model.predict(features[test])
        raw_metrics_rows.append(
            {
                "model": model_name,
                "n": int(test.sum()),
                **_prediction_metrics(data["y"][test], raw_predictions),
            }
        )
        for image_id, target, prediction in zip(
            data["image_id"][test], data["y"][test], raw_predictions
        ):
            prediction_rows.append(
                {
                    "image_id": image_id,
                    "model": model_name,
                    "true_label": CLASSES[int(target)],
                    "pred_label": CLASSES[int(prediction)],
                    "correct": int(target == prediction),
                }
            )
        zero_shot_logits = data["rgb_logits"]
        if model_name == "rgb_depth":
            zero_shot_logits = fuse_logits(
                zero_shot_logits, data["depth_logits"], selected_depth_weight
            )
        routed_probabilities, routes = route_by_confidence(
            model.predict_proba(features), _softmax(zero_shot_logits)
        )
        predictions = routed_probabilities[test].argmax(axis=1)
        routed_metrics_rows.append(
            {
                "model": model_name,
                "n": int(test.sum()),
                "linear_probe_routes": int((routes[test] == "linear_probe").sum()),
                "zero_shot_routes": int((routes[test] == "zero_shot").sum()),
                **_prediction_metrics(data["y"][test], predictions),
            }
        )
        for image_id, target, prediction, route in zip(
            data["image_id"][test], data["y"][test], predictions, routes[test]
        ):
            routed_prediction_rows.append(
                {
                    "image_id": image_id,
                    "model": model_name,
                    "true_label": CLASSES[int(target)],
                    "pred_label": CLASSES[int(prediction)],
                    "route": route,
                    "correct": int(target == prediction),
                }
            )
    config = {
        "classes": list(CLASSES),
        "model_type": "frozen_clip_linear_probe",
        "clip_model": "ViT-B/32",
        "localizer": YOLO_WEIGHTS.name,
        "depth_model": "Depth Anything V2 Small",
        "features": {name: int(features.shape[1]) for name, features in feature_sets.items()},
        "selected_C": {name: float(model.C) for name, model in models.items()},
        "zero_shot_depth_weight": selected_depth_weight,
        "prediction_policy": "route each image to the linear probe or zero-shot prior with higher top probability",
        "selection": "regularization and zero-shot depth weight selected on validation only; final probes refit on train+validation",
    }
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (root / "model.json").write_text(json.dumps(config, indent=2))
    validation = pd.concat(selections, ignore_index=True)
    validation.to_csv(results_dir / "validation_probe_selection.csv", index=False)
    depth_weight_selection.to_csv(
        results_dir / "validation_zero_shot_depth_weight.csv", index=False
    )
    results = pd.DataFrame(raw_metrics_rows)
    results.to_csv(results_dir / "metrics.csv", index=False)
    pd.DataFrame(raw_metrics_rows).to_csv(results_dir / "raw_probe_metrics.csv", index=False)
    pd.DataFrame(routed_metrics_rows).to_csv(results_dir / "routed_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(results_dir / "predictions.csv", index=False)
    pd.DataFrame(routed_prediction_rows).to_csv(
        results_dir / "routed_predictions.csv", index=False
    )
    print(validation.to_string(index=False))
    print(depth_weight_selection.to_string(index=False))
    print("Raw linear probes:")
    print(pd.DataFrame(raw_metrics_rows).to_string(index=False))
    print("Routed deployment classifiers:")
    print(pd.DataFrame(routed_metrics_rows).to_string(index=False))


def infer_one(root: Path, image_path: Path) -> dict[str, object]:
    config = json.loads((root / "model.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    localizer = load_localizer()
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError(image_path)
    crop = localize_bgr(localizer, original)
    temp_dir = root / "external-cache"
    temp_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(image_path.resolve()).encode()).hexdigest()[:16]
    rgb_path = temp_dir / f"{digest}_rgb.jpg"
    depth_path = temp_dir / f"{digest}_depth.png"
    cv2.imwrite(str(rgb_path), crop)
    depth_model = load_depth_model(torch.device(device))
    with torch.no_grad():
        depth = depth_model.infer_image(crop, input_size=336)
    depth = ((depth - depth.min()) / (depth.max() - depth.min() + 1e-8) * 255).astype(np.uint8)
    cv2.imwrite(str(depth_path), depth)
    model, preprocess = load_clip_model(device)
    rgb_text = prompt_features(model, device, RGB_PROMPTS)
    depth_text = prompt_features(model, device, DEPTH_PROMPTS)
    rgb_feature = encode_image(model, preprocess, device, rgb_path)
    global_rgb_feature = encode_image(model, preprocess, device, image_path)
    depth_feature = encode_image(model, preprocess, device, depth_path)
    rgb_logits = (100 * rgb_feature @ rgb_text.T).float().cpu().numpy()
    depth_logits = (100 * depth_feature @ depth_text.T).float().cpu().numpy()
    if config.get("model_type") == "frozen_clip_linear_probe":
        rgb_array = rgb_feature.float().cpu().numpy()
        global_rgb_array = global_rgb_feature.float().cpu().numpy()
        depth_array = depth_feature.float().cpu().numpy()
        feature_sets = build_feature_sets(rgb_array, global_rgb_array, depth_array)
        probe_probabilities = {
            model_name: joblib.load(root / "models" / f"{model_name}.joblib").predict_proba(
                features
            )
            for model_name, features in feature_sets.items()
        }
        zero_shot_probabilities = {
            "rgb_only": _softmax(rgb_logits),
            "rgb_depth": _softmax(
                fuse_logits(rgb_logits, depth_logits, float(config["zero_shot_depth_weight"]))
            ),
        }
        probabilities: dict[str, np.ndarray] = {}
        routes: dict[str, str] = {}
        for model_name in ("rgb_only", "rgb_depth"):
            routed, route = route_by_confidence(
                probe_probabilities[model_name], zero_shot_probabilities[model_name]
            )
            probabilities[model_name] = routed[0]
            routes[model_name] = str(route[0])

        def probe_result(values: np.ndarray) -> dict[str, object]:
            order = values.argsort()[::-1]
            return {
                "label": CLASSES[int(order[0])],
                "confidence": round(float(values[order[0]]), 6),
                "top": [
                    {"label": CLASSES[int(index)], "confidence": round(float(values[index]), 6)}
                    for index in order
                ],
            }

        return {
            "image": str(image_path.resolve()),
            "model_type": config["model_type"],
            "rgb_only": {"route": routes["rgb_only"], **probe_result(probabilities["rgb_only"])},
            "rgb_depth": {"route": routes["rgb_depth"], **probe_result(probabilities["rgb_depth"])},
        }
    fused = fuse_logits(rgb_logits, depth_logits, float(config["depth_weight"]))

    def result(logits: np.ndarray) -> dict[str, object]:
        shifted = logits[0] - logits[0].max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        order = probabilities.argsort()[::-1]
        return {
            "label": CLASSES[int(order[0])],
            "confidence": round(float(probabilities[order[0]]), 6),
            "top": [
                {"label": CLASSES[int(index)], "confidence": round(float(probabilities[index]), 6)}
                for index in order
            ],
        }

    return {
        "image": str(image_path.resolve()),
        "depth_weight": config["depth_weight"],
        "rgb_only": result(rgb_logits),
        "rgb_depth": result(fused),
    }


def command_predict(args: argparse.Namespace) -> None:
    print(json.dumps(infer_one(args.root.resolve(), args.image.resolve()), indent=2))


def command_verify_data(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.root.resolve() / "manifest.csv")
    counts = manifest.groupby("label").image_id.nunique().reindex(CLASSES, fill_value=0)
    if int(counts.min()) < args.min_per_class:
        raise AssertionError(f"Need >={args.min_per_class} source images per class:\n{counts}")
    if set(manifest.split) != {"train", "val", "test"}:
        raise AssertionError("Missing split")
    if (manifest.groupby("image_id").split.nunique() > 1).any():
        raise AssertionError("Source leakage between splits")
    print(counts.to_string())
    print("ROBUST_DATA_OK")


def command_verify_models(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    config = json.loads((root / "model.json").read_text())
    if tuple(config["classes"]) != CLASSES:
        raise AssertionError("Class vocabulary mismatch")
    if config.get("model_type") == "frozen_clip_linear_probe":
        expected_dimensions = {"rgb_only": 1024, "rgb_depth": 1536}
        for model_name, dimension in expected_dimensions.items():
            model = joblib.load(root / "models" / f"{model_name}.joblib")
            np.testing.assert_array_equal(model.classes_, np.arange(len(CLASSES)))
            if int(model.n_features_in_) != dimension:
                raise AssertionError(f"{model_name} has {model.n_features_in_} features, expected {dimension}")
    for path in (YOLO_WEIGHTS, CLIP_CACHE, PROJECT_ROOT / "run-local" / "_models" / "depth_anything_v2_vits.pth"):
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    print("ROBUST_MODELS_OK")


def command_verify_results(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    metrics = pd.read_csv(root / "results" / "metrics.csv")
    if set(metrics.model) != {"rgb_only", "rgb_depth"}:
        raise AssertionError("Missing models")
    if float(metrics.accuracy.min()) < args.min_accuracy:
        raise AssertionError(f"Accuracy below {args.min_accuracy}:\n{metrics}")
    by_model = metrics.set_index("model").accuracy
    if args.require_depth_gain and float(by_model["rgb_depth"]) <= float(by_model["rgb_only"]):
        raise AssertionError("RGB+depth must beat RGB-only on held-out accuracy")
    predictions = pd.read_csv(root / "results" / "predictions.csv")
    ids = {model: set(group.image_id) for model, group in predictions.groupby("model")}
    if ids["rgb_only"] != ids["rgb_depth"]:
        raise AssertionError("Unpaired test IDs")
    print(metrics.to_string(index=False))
    print("ROBUST_RESULTS_OK")


def command_verify_external(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    assert_external_is_unseen(manifest, args.image)
    output = infer_one(root, args.image.resolve())
    if output["rgb_only"]["label"] != args.label or output["rgb_depth"]["label"] != args.label:
        raise AssertionError(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))
    print("ROBUST_EXTERNAL_OK")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)

    def root_arg(sub):
        sub.add_argument("--root", type=Path, default=DEFAULT_ROOT)

    prepare = subs.add_parser("prepare")
    root_arg(prepare)
    prepare.add_argument("--target-per-class", type=int, default=30)
    prepare.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    prepare.add_argument("--seed", type=int, default=29)
    prepare.set_defaults(func=command_prepare)
    localize = subs.add_parser("localize")
    root_arg(localize)
    localize.set_defaults(func=command_localize)
    depth = subs.add_parser("depth")
    root_arg(depth)
    depth.set_defaults(func=command_depth)
    embed = subs.add_parser("embed")
    root_arg(embed)
    embed.set_defaults(func=command_embed)
    fit = subs.add_parser("fit")
    root_arg(fit)
    fit.set_defaults(func=command_fit)
    predict = subs.add_parser("predict")
    root_arg(predict)
    predict.add_argument("--image", type=Path, required=True)
    predict.set_defaults(func=command_predict)
    verify_data = subs.add_parser("verify-data")
    root_arg(verify_data)
    verify_data.add_argument("--min-per-class", type=int, default=25)
    verify_data.set_defaults(func=command_verify_data)
    verify_models = subs.add_parser("verify-models")
    root_arg(verify_models)
    verify_models.set_defaults(func=command_verify_models)
    verify_results = subs.add_parser("verify-results")
    root_arg(verify_results)
    verify_results.add_argument("--min-accuracy", type=float, default=0.70)
    verify_results.add_argument("--require-depth-gain", action="store_true")
    verify_results.set_defaults(func=command_verify_results)
    verify_external = subs.add_parser("verify-external")
    root_arg(verify_external)
    verify_external.add_argument("--image", type=Path, required=True)
    verify_external.add_argument("--label", choices=CLASSES, required=True)
    verify_external.set_defaults(func=command_verify_external)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
