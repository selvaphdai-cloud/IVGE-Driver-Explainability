#!/usr/bin/env python3
"""Resumable MediaPipe extraction for State Farm and Custom Collected Dataset images."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

BODY_IDS = (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
FACE_IDS = (1, 4, 10, 13, 14, 17, 33, 61, 78, 93, 127, 133, 145, 152, 159, 199, 234, 263, 291, 308, 323, 356, 362, 374, 386, 454, 468, 473)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_metadata(dataset: str, root: Path) -> pd.DataFrame:
    if dataset == "state_farm":
        table = pd.read_csv(root / "driver_imgs_list.csv")
        rows = []
        for index, row in table.iterrows():
            relative = Path("imgs") / "train" / str(row["classname"]) / str(row["img"])
            rows.append({"sample_index": index, "sample_id": f"{row['subject']}__{row['classname']}__{row['img']}", "subject_id": row["subject"], "sequence_id": "", "class_label": row["classname"], "relative_path": relative.as_posix()})
        frame = pd.DataFrame(rows)
    else:
        rows = []
        for folder in sorted(path for path in root.iterdir() if path.is_dir()):
            label = folder.name.split()[0]
            if not label.startswith("c"):
                continue
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in EXTENSIONS:
                    rows.append({"sample_index": len(rows), "sample_id": f"amrita__{label}__{path.name}", "subject_id": "", "sequence_id": folder.name, "class_label": label, "relative_path": path.relative_to(root).as_posix()})
        frame = pd.DataFrame(rows)
    for relative in frame["relative_path"]:
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)
    return frame


def open_array(path: Path, shape: tuple[int, ...], resume: bool) -> np.memmap:
    mode = "r+" if resume and path.exists() else "w+"
    array = np.lib.format.open_memmap(path, mode=mode, dtype=np.float32, shape=shape)
    if mode == "w+":
        array[:] = np.nan
    return array


def crop_face(image: np.ndarray, pose_landmarks: list | None) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    if not pose_landmarks:
        return image, (0, 0, width, height)
    points = []
    for index in (0, 1, 2, 3, 4, 7, 8, 9, 10):
        landmark = pose_landmarks[index]
        if np.isfinite(landmark.x) and np.isfinite(landmark.y):
            points.append((landmark.x * width, landmark.y * height))
    if len(points) < 3:
        return image, (0, 0, width, height)
    values = np.asarray(points)
    x0, y0 = values.min(axis=0)
    x1, y1 = values.max(axis=0)
    face_width = max(x1 - x0, 0.12 * width)
    face_height = max(y1 - y0, 0.16 * height)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half_w, half_h = 1.20 * face_width, 1.35 * face_height
    left, top = max(0, int(cx - half_w)), max(0, int(cy - half_h))
    right, bottom = min(width, int(cx + half_w)), min(height, int(cy + half_h))
    if right - left < 32 or bottom - top < 32:
        return image, (0, 0, width, height)
    return image[top:bottom, left:right], (left, top, right, bottom)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["state_farm", "custom", "amrita"], required=True, help="custom = the Custom Collected Dataset (also accepted as amrita)")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--face-model", type=Path, required=True)
    parser.add_argument("--pose-model", type=Path, required=True)
    parser.add_argument("--hand-model", type=Path, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = build_metadata(args.dataset, args.dataset_root)
    metadata_path = args.output / "metadata.csv"
    if metadata_path.exists():
        old = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
        if old["relative_path"].tolist() != metadata["relative_path"].astype(str).tolist():
            raise RuntimeError("Metadata changed; refusing unsafe resume")
    else:
        metadata.to_csv(metadata_path, index=False)
    n = len(metadata)
    resume = (args.output / "completed.npy").exists()
    body = open_array(args.output / "body.npy", (n, len(BODY_IDS), 4), resume)
    face = open_array(args.output / "face.npy", (n, len(FACE_IDS), 3), resume)
    hands = open_array(args.output / "hands.npy", (n, 2, 21, 3), resume)
    quality = open_array(args.output / "quality.npy", (n, 7), resume)
    if resume:
        completed = np.lib.format.open_memmap(args.output / "completed.npy", mode="r+", dtype=np.uint8, shape=(n,))
    else:
        completed = np.lib.format.open_memmap(args.output / "completed.npy", mode="w+", dtype=np.uint8, shape=(n,)); completed[:] = 0

    BaseOptions = mp.tasks.BaseOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    base = lambda path: BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.CPU)
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(base_options=base(args.pose_model), running_mode=VisionRunningMode.IMAGE, num_poses=1, min_pose_detection_confidence=0.35, min_pose_presence_confidence=0.35)
    face_options = mp.tasks.vision.FaceLandmarkerOptions(base_options=base(args.face_model), running_mode=VisionRunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.35, min_face_presence_confidence=0.35)
    hand_options = mp.tasks.vision.HandLandmarkerOptions(base_options=base(args.hand_model), running_mode=VisionRunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.25, min_hand_presence_confidence=0.25)
    errors: list[dict[str, object]] = []
    pending = np.flatnonzero(np.asarray(completed) == 0)
    print(f"dataset={args.dataset} samples={n} pending={len(pending)}", flush=True)
    start = time.perf_counter()
    with mp.tasks.vision.PoseLandmarker.create_from_options(pose_options) as pose_model, mp.tasks.vision.FaceLandmarker.create_from_options(face_options) as face_model, mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hand_model:
        for number, index in enumerate(pending, 1):
            path = args.dataset_root / metadata.iloc[index]["relative_path"]
            try:
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("cv2.imread returned None")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                pose_result = pose_model.detect(image)
                pose_landmarks = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
                if pose_landmarks:
                    for out_i, source_i in enumerate(BODY_IDS):
                        lm = pose_landmarks[source_i]
                        body[index, out_i] = (lm.x, lm.y, lm.z, lm.visibility)

                face_crop, (left, top, right, bottom) = crop_face(rgb, pose_landmarks)
                face_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(face_crop))
                face_result = face_model.detect(face_image)
                if face_result.face_landmarks:
                    landmarks = face_result.face_landmarks[0]
                    full_h, full_w = rgb.shape[:2]
                    crop_w, crop_h = right - left, bottom - top
                    for out_i, source_i in enumerate(FACE_IDS):
                        lm = landmarks[source_i]
                        face[index, out_i] = ((left + lm.x * crop_w) / full_w, (top + lm.y * crop_h) / full_h, lm.z * crop_w / full_w)

                hand_result = hand_model.detect(image)
                for hand_points, handedness in zip(hand_result.hand_landmarks, hand_result.handedness):
                    label = handedness[0].category_name.lower() if handedness else ""
                    side = 0 if label == "left" else 1
                    for point_i, lm in enumerate(hand_points):
                        hands[index, side, point_i] = (lm.x, lm.y, lm.z)

                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                quality[index] = (
                    float(pose_landmarks is not None),
                    float(bool(face_result.face_landmarks)),
                    float(np.isfinite(hands[index, 0]).any()),
                    float(np.isfinite(hands[index, 1]).any()),
                    float(gray.mean() / 255.0),
                    float(gray.std() / 255.0),
                    float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var())),
                )
                completed[index] = 1
            except Exception as exc:
                errors.append({"sample_index": int(index), "relative_path": str(metadata.iloc[index]["relative_path"]), "error": type(exc).__name__ + ": " + str(exc)})
                completed[index] = 2
            if number % args.checkpoint_every == 0 or number == len(pending):
                for array in (body, face, hands, quality, completed): array.flush()
                elapsed = time.perf_counter() - start
                print(f"processed={number}/{len(pending)} rate={number/max(elapsed,1e-9):.2f} images/s errors={len(errors)}", flush=True)
    pd.DataFrame(errors, columns=["sample_index", "relative_path", "error"]).to_csv(args.output / "extraction_errors.csv", index=False)
    detection = {"pose": float(np.nanmean(quality[:, 0])), "face": float(np.nanmean(quality[:, 1])), "left_hand": float(np.nanmean(quality[:, 2])), "right_hand": float(np.nanmean(quality[:, 3]))}
    (args.output / "detection_rates.json").write_text(json.dumps(detection, indent=2) + "\n")
    provenance = {"dataset": args.dataset, "dataset_root": str(args.dataset_root), "sample_count": n, "completed": int(np.sum(completed == 1)), "errors": int(np.sum(completed == 2)), "face_model_sha256": sha256(args.face_model), "pose_model_sha256": sha256(args.pose_model), "hand_model_sha256": sha256(args.hand_model), "mediapipe": mp.__version__, "opencv": cv2.__version__}
    (args.output / "extraction_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"complete": int(np.sum(completed == 1)), "detection_rates": detection}), flush=True)
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
