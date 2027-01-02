import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from dataset import ANNOTATIONS, has_pose, load_annotations
from errors import draw_scene, find_photo
from train import RESULTS, get_predictions
from models.athlete_poses import SAME_PERSON, AthletePoses, athletes_size, distance

PARTS = ANNOTATIONS.parent / "sam_pmpose"
SAM_ANNOTATIONS = ANNOTATIONS.parent / "annotations_sam_pmpose.json"
FILLED_ANNOTATIONS = ANNOTATIONS.parent / "annotations_filled.json"
# A missing athlete is followed from a photo with both, at most MAX_DISTANCE frames away and without cuts longer than MAX_CUT
MAX_DISTANCE, MAX_CUT = 90, 10
TRACKING_STEP = 5
CHUNK = 64

def pending_photos(photos, step):
    done = set(load_parts()[0])
    rows = np.flatnonzero(photos["frame"] % step == 0)
    return [row for row in rows if photos["image"].iat[row] not in done]
def load_parts():
    images, poses = [], [np.empty((0, 2, 17, 3), dtype=np.float32)]
    for path in sorted(PARTS.glob("*.npz")):
        with np.load(path) as part:
            images.extend(part["images"].tolist())
            poses.append(part["poses"])
    return images, np.concatenate(poses)
def save_part(images, poses):
    PARTS.mkdir(exist_ok=True)
    path = PARTS / f"{images[0]}_{images[-1]}_{len(images)}.npz"
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as file:
        np.savez_compressed(file, images=np.array(images), poses=poses)
    os.replace(temporary, path)
def make_chunks(rows):
    return [rows[start:start + CHUNK] for start in range(0, len(rows), CHUNK)]
def measure_speed(model, photos, vicos, step, chunks=6):
    # Times chunks spread over the dataset. They are saved too, so the work is not lost
    everything = make_chunks(pending_photos(photos, step))
    sample = [everything[i] for i in np.unique(np.linspace(0, len(everything) - 1, chunks + 2).astype(int)[1:-1])] if everything else []
    start = time.perf_counter()
    for rows in sample:
        process_chunk(model, photos, vicos, rows)
    return (time.perf_counter() - start) / max(sum(map(len, sample)), 1)
def complete_skeletons(photos, vicos, step):
    # Does only the photos without a skeleton. It can be stopped at any moment and continues from there
    if not pending_photos(photos, step):
        print("All the skeletons are ready")
        return
    model = AthletePoses()
    seconds = measure_speed(model, photos, vicos, step)
    print(f"{seconds:.2f} s per photo, about {len(pending_photos(photos, step)) * seconds / 3600:.1f} hours left")
    make_skeletons(model, photos, vicos, step)
    del model
    torch.cuda.empty_cache()
def make_skeletons(model, photos, vicos, step):
    chunks = make_chunks(pending_photos(photos, step))
    for rows in tqdm(chunks, unit="chunk"):
        process_chunk(model, photos, vicos, rows)
def process_chunk(model, photos, vicos, rows):
    images = photos["image"].to_numpy()
    groups, alone = {}, []
    for row in rows:
        start = None if photos["both"].iat[row] else find_start(photos, row)
        if start is None:
            alone.append(row)
        else:
            groups.setdefault((start, row > start), []).append(row)
    clips = [make_clip(start, targets) for (start, _), targets in groups.items()]
    with ThreadPoolExecutor(8) as pool:
        needed = sorted({*rows, *(row for clip in clips for row in clip)})
        loaded = dict(zip(needed, pool.map(lambda row: read_photo(images[row]), needed)))
    masks = {row: model.masks_from_photo(loaded[row], vicos[row]) for row in alone}
    for clip, targets in zip(clips, groups.values()):
        found = dict(zip(clip, model.masks_from_video([loaded[row] for row in clip], vicos[clip[0]])))
        masks.update({row: found[row] for row in targets})
    poses = model.pose_pairs([loaded[row] for row in rows], [masks[row] for row in rows], vicos[rows])
    save_part(images[rows].tolist(), poses)
def find_start(photos, row):
    # Closest photo with both athletes, before or after
    frame, video, both = photos["frame"].to_numpy(), photos["video"].to_numpy(), photos["both"].to_numpy()
    found = []
    for step in (-1, 1):
        other = row + step
        while 0 <= other < len(frame) and video[other] == video[row] and abs(frame[other] - frame[other - step]) <= MAX_CUT and abs(frame[other] - frame[row]) <= MAX_DISTANCE:
            if both[other]:
                found.append(other)
                break
            other += step
    return min(found, key=lambda other: abs(other - row)) if found else None
def make_clip(start, targets):
    # From the start to the farthest target, with photos in between so that the athletes move little from one to the next
    last = max(targets, key=lambda row: abs(row - start))
    direction = 1 if last > start else -1
    wanted = {start, *targets, *range(start, last, direction * TRACKING_STEP)}
    return sorted(wanted, reverse=direction < 0)
def read_photo(image):
    data = np.fromfile(find_photo(image), dtype=np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
def save_annotations(photos, vicos):
    """Write the SAM + PMPose file and ViCoS with its missing athletes filled in. ViCoS/annotations.json is only read."""
    images, poses = load_parts()
    row_of = {image: row for row, image in enumerate(photos["image"])}
    rows = np.array([row_of[image] for image in images])
    order = np.argsort(rows)
    rows, poses = rows[order], poses[order]
    filled = vicos[rows].copy()
    added = ~has_pose(filled) & has_pose(poses)
    for i, athlete in np.argwhere(added):
        rival = filled[i, 1 - athlete]
        if distance(poses[i, athlete], rival, athletes_size(poses[i, athlete], rival)) < SAME_PERSON:
            added[i, athlete] = False
    filled[added] = poses[added]
    chosen = photos.iloc[rows]
    # Files that are already up to date stay as they are, so nothing is trained again
    newest = max(path.stat().st_mtime for path in PARTS.glob("*.npz"))
    if not all(path.exists() and path.stat().st_mtime > newest for path in (SAM_ANNOTATIONS, FILLED_ANNOTATIONS)):
        write_annotations(SAM_ANNOTATIONS, chosen, poses)
        write_annotations(FILLED_ANNOTATIONS, chosen, filled, added)
    return {"ViCoS": vicos[rows], "SAM + PMPose": poses, "ViCoS filled": filled}, chosen.reset_index(drop=True)
def write_annotations(path, photos, poses, filled=None):
    annotations = []
    for i, (image, frame, position) in enumerate(photos[["image", "frame", "position"]].itertuples(index=False)):
        annotation = {"image": image, "frame": int(frame), "position": position}
        for athlete in np.flatnonzero(~np.isnan(poses[i, :, 0, 0])):
            annotation[f"pose{athlete + 1}"] = poses[i, athlete].round(3).tolist()
        if filled is not None:
            annotation["filled"] = [int(athlete) + 1 for athlete in np.flatnonzero(filled[i])]
        annotations.append(annotation)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(annotations), encoding="utf-8")
    os.replace(temporary, path)
def show_filled(photos, versions, scenes=6):
    # Photos where ViCoS has one athlete and the new skeletons add the other, each from a different position
    added = has_pose(versions["ViCoS filled"]) & ~has_pose(versions["ViCoS"])
    candidates = photos[added.any(axis=1)]
    chosen = candidates.groupby("position").sample(1, random_state=0)
    for row in chosen.sample(min(scenes, len(chosen)), random_state=0).index:
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.4), dpi=60, layout="constrained")
        for ax, name in zip(axes, ["ViCoS", "ViCoS filled"]):
            ax.axis("off")
            draw_scene(ax, photos["image"].iat[row], versions[name][row])
            ax.set_title(name, fontsize=20)
        axes[0].set_xlim(axes[1].get_xlim())
        axes[0].set_ylim(axes[1].get_ylim())
        plt.show()
def count_missing(versions):
    return {name: f"{(~has_pose(poses)).mean():.1%}" for name, poses in versions.items()}
def get_fresh_predictions(name, annotations):
    # Trains again when the skeletons are newer than the saved predictions
    paths = [RESULTS / f"{name}.csv", RESULTS / f"{name}_transfer.csv"]
    stale = any(path.exists() and path.stat().st_mtime < annotations.stat().st_mtime for path in paths)
    with warnings.catch_warnings():
        # A photo without any skeleton has nothing to center
        warnings.filterwarnings("ignore", "All-NaN", RuntimeWarning)
        return get_predictions(name, annotations, retrain=stale)
 