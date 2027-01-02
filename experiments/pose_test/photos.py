import json
import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor
from models.pmpose import estimate_pose, load_pmpose
from models.sam import load_masks, masks_from_clip, masks_from_photo, save_masks

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ViCoS" / "annotations.json").exists())
IMAGES_DIR = ROOT / "ViCoS" / "images"
if (IMAGES_DIR / "images").is_dir():
    IMAGES_DIR = IMAGES_DIR / "images"
OUT = ROOT / "experiments" / "pose_test"
PREFERENCES_FILE = OUT / "preferences.json"
SEED = 7
JOINTS = ["left shoulder", "right shoulder", "left elbow", "right elbow", "left wrist", "right wrist", "left hip", "right hip", "left knee", "right knee", "left ankle", "right ankle"]
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
COLORS = {1: (244, 114, 48), 2: (37, 125, 224)}
QUOTA = {"half_guard1": 25, "half_guard2": 25, "back1": 20, "back2": 20, "side_control1": 20, "side_control2": 20, "turtle1": 10, "turtle2": 10, "mount1": 10, "mount2": 10, "closed_guard1": 5, "closed_guard2": 5, "open_guard1": 5, "open_guard2": 5, "5050_guard": 5, "standing": 5}
MATCH = np.repeat(np.arange(6), [3, 3, 3, 2, 3, 2])
SAM_WEIGHTS = "facebook/sam2.1-hiera-large"
MAX_GAP, MAX_DISTANCE, MAX_CLIP = 10, 90, 24


def load_annotations():
    rows = json.loads((ROOT / "ViCoS" / "annotations.json").read_text())
    table = pd.DataFrame({"image": [r["image"] for r in rows], "position": [r["position"] for r in rows]})
    table["video"] = table["image"].str[:2].astype(int)
    table["frame"] = table["image"].str[2:].astype(int)
    table["match"] = MATCH[table["video"]]
    poses = np.full((len(rows), 2, 17, 3), np.nan, dtype=np.float32)
    for i, r in enumerate(rows):
        for a in (1, 2):
            if r.get(f"pose{a}"):
                poses[i, a - 1] = r[f"pose{a}"]
    order = np.lexsort((table["frame"], table["video"]))
    return table.iloc[order].reset_index(drop=True), poses[order]


def present_athletes(vicos):
    return ~np.isnan(vicos[:, :, 0, 0])


def row_index(df):
    return {image: i for i, image in enumerate(df["image"])}


def select_photos(df, seed=SEED):
    rng = np.random.default_rng(seed)
    chosen = []
    for position, amount in QUOTA.items():
        group = df[df["position"] == position].sort_values(["match", "frame"])
        moments = group[["match", "frame"]].drop_duplicates()
        for part in np.array_split(np.arange(len(moments)), amount):
            moment = moments.iloc[rng.choice(part)]
            cameras = group[(group["match"] == moment["match"]) & (group["frame"] == moment["frame"])]
            chosen.append(cameras["image"].iat[rng.integers(len(cameras))])
    rng.shuffle(chosen)
    return chosen


def pick_check_photos(df, present, picked):
    rng = np.random.default_rng(SEED + 1)
    chosen = []
    for position in ["half_guard1", "back2", "side_control1", "half_guard2"]:
        far = [i for i in df.index[df["position"] == position] if not ((picked["match"] == df["match"].iat[i]) & ((picked["frame"] - df["frame"].iat[i]).abs() < 60)).any()]
        pool = [i for i in far if present[i].all() == (position != "half_guard2")]
        chosen.append(df["image"].iat[rng.choice(pool)])
    return chosen


def read_photo(image):
    data = np.fromfile(IMAGES_DIR / f"{image}.jpg", dtype=np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def find_clip(df, present, i):
    best = None
    for step in (-1, 1):
        j = i
        while 0 <= j + step < len(df) and df["video"].iat[j + step] == df["video"].iat[i] and abs(df["frame"].iat[j + step] - df["frame"].iat[j]) <= MAX_GAP and abs(df["frame"].iat[j + step] - df["frame"].iat[i]) <= MAX_DISTANCE:
            j += step
            if present[j].all():
                if best is None or abs(j - i) < abs(best - i):
                    best = j
                break
    if best is None:
        return None
    return np.unique(np.linspace(best, i, min(abs(best - i) + 1, MAX_CLIP)).round().astype(int))[::1 if best < i else -1]


def free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sam(images, df, vicos, device="cuda"):
    present, row_of = present_athletes(vicos), row_index(df)
    folder = OUT / "masks"
    folder.mkdir(exist_ok=True)
    todo = [image for image in images if not (folder / f"{image}.npz").exists()]
    partial = [image for image in todo if not present[row_of[image]].all()]
    found = {}
    start = time.perf_counter()
    if todo:
        model, processor = Sam2Model.from_pretrained(SAM_WEIGHTS).to(device).eval(), Sam2Processor.from_pretrained(SAM_WEIGHTS)
        for image in todo:
            photo = read_photo(image)
            found[image] = masks_from_photo(model, processor, photo, vicos[row_of[image]]), photo.shape[:2]
        del model
        free_gpu()
    if partial:
        model, processor = Sam2VideoModel.from_pretrained(SAM_WEIGHTS).to(device).eval(), Sam2VideoProcessor.from_pretrained(SAM_WEIGHTS)
        for image in partial:
            clip = find_clip(df, present, row_of[image])
            if clip is not None:
                frames = [read_photo(df["image"].iat[j]) for j in clip]
                tracked = masks_from_clip(model, processor, frames, vicos[clip[0]])
                found[image] = [t if t is not None and t.any() else own for own, t in zip(found[image][0], tracked)], found[image][1]
        del model
        free_gpu()
    for image, (masks, shape) in found.items():
        save_masks(folder / f"{image}.npz", masks, shape)
    return len(todo), time.perf_counter() - start


def run_pmpose(images, device="cuda"):
    file = OUT / "poses_pmpose.json"
    poses = json.loads(file.read_text()) if file.exists() else {}
    todo = [image for image in images if image not in poses]
    if not todo:
        return poses, 0, 0
    model = load_pmpose(hf_hub_download("vrg-prague/BBoxMaskPose", "PMPose/PMPose-h-1.0.0.pth"), device=device)
    start = time.perf_counter()
    for image in todo:
        photo = read_photo(image)
        masks = load_masks(OUT / "masks" / f"{image}.npz")
        poses[image] = [None if m is None else estimate_pose(model, photo, m, half=device == "cuda").tolist() for m in masks]
    seconds = time.perf_counter() - start
    file.write_text(json.dumps(poses))
    del model
    free_gpu()
    return poses, len(todo), seconds


def draw_skeletons(ax, photo, poses, masks=None):
    shown = photo.copy()
    if masks is not None:
        for a, m in enumerate(masks):
            if m is not None:
                shown[m] = (0.55 * shown[m] + 0.45 * np.array(COLORS[a + 1])).astype(np.uint8)
    ax.imshow(shown)
    known = [np.asarray(p, dtype=float) for p in poses if p is not None and not np.isnan(np.asarray(p, dtype=float)).all()]
    for a, pose in enumerate(poses):
        if pose is None:
            continue
        pose = np.asarray(pose, dtype=float)
        color = np.array(COLORS[a + 1]) / 255
        for s, e in BONES:
            ax.plot(pose[[s, e], 0], pose[[s, e], 1], color="white", linewidth=5)
            ax.plot(pose[[s, e], 0], pose[[s, e], 1], color=color, linewidth=3)
        ax.scatter(pose[5:17, 0], pose[5:17, 1], color=color, edgecolor="white", s=45, zorder=3)
    if known:
        points = np.concatenate([p[5:17, :2] for p in known])
        low, high = np.nanmin(points, axis=0), np.nanmax(points, axis=0)
        margin = 0.25 * (high - low).max()
        ax.set_xlim(max(low[0] - margin, 0), min(high[0] + margin, photo.shape[1]))
        ax.set_ylim(min(high[1] + margin, photo.shape[0]), max(low[1] - margin, 0))
    ax.axis("off")


def compare(images, poses, df, vicos, title=None):
    row_of = row_index(df)
    for image in images:
        i = row_of[image]
        photo = read_photo(image)
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), layout="constrained")
        draw_skeletons(axes[0], photo, vicos[i])
        draw_skeletons(axes[1], photo, poses[image], load_masks(OUT / "masks" / f"{image}.npz"))
        x, y = [np.array([ax.get_xlim() for ax in axes]), np.array([ax.get_ylim() for ax in axes])]
        for ax in axes:
            ax.set_xlim(x[:, 0].min(), x[:, 1].max())
            ax.set_ylim(y[:, 0].max(), y[:, 1].min())
        axes[0].set_title("ViCoS", fontsize=15)
        axes[1].set_title("SAM + PMPose", fontsize=15)
        fig.suptitle(f"{df['position'].iat[i]} ({image})" + (f", {title[image]}" if title else ""), fontsize=15)
        plt.show()
