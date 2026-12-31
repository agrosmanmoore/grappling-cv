import json
from pathlib import Path
import numpy as np
import pandas as pd
ANNOTATIONS = Path(__file__).parent.parent / "ViCoS" / "annotations.json"
FPS = 30
MATCHES = {1: [0, 1, 2], 2: [3, 4, 5], 3: [6, 7, 8], 4: [9, 10], 5: [11, 12, 13], 6: [14, 15]}
def load_annotations(path=ANNOTATIONS):
    with open(path, encoding="utf-8") as file:
        annotations = sorted(json.load(file), key=lambda annotation: annotation["image"])
    photos = pd.DataFrame(annotations, columns=["image", "frame", "position"])
    photos["video"] = photos["image"].str[:2].astype(int)
    photos["match"] = photos["video"].map({video: match for match, videos in MATCHES.items() for video in videos})
    poses = np.full((len(photos), 2, 17, 3), np.nan, dtype=np.float32)
    for i, annotation in enumerate(annotations):
        for athlete, key in enumerate(["pose1", "pose2"]):
            if annotation.get(key):
                poses[i, athlete] = annotation[key]
    photos["both"] = has_pose(poses).all(axis=1)
    return photos, poses
def has_pose(poses):
    return ~np.isnan(poses[:, :, 0, 0])
def make_features(poses):
    # Both athletes share one center and one scale, so their relative position is kept
    xy, confidence = poses[..., :2], poses[..., 2:]
    low, high = np.nanmin(xy, axis=(1, 2)), np.nanmax(xy, axis=(1, 2))
    center = ((low + high) / 2)[:, None, None]
    scale = (high - low).max(axis=1)[:, None, None, None]
    keypoints = np.concatenate([(xy - center) / scale, confidence], axis=-1)
    # A missing athlete is all zeros, and the last two columns say who is present
    keypoints = np.nan_to_num(keypoints.reshape(len(poses), -1))
    return np.hstack([keypoints, has_pose(poses)]).astype(np.float32)
