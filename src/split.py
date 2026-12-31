from pathlib import Path
import numpy as np
import pandas as pd
from dataset import FPS, MATCHES
SPLIT = Path(__file__).with_name("split.csv")
FOLDS = 5
MIN_SECTION = 30 * FPS
# 10 seconds for the pose to change plus 2 for the drift between cameras
GAP = 12 * FPS
def build_split(photos):
    # Only needed to create split.csv again
    blocks = []
    for match, videos in MATCHES.items():
        camera = photos[photos["video"] == videos[0]].sort_values("frame")
        for section, start, end in find_sections(camera):
            edges = np.linspace(start, end + 1, FOLDS + 1).astype(int)
            for fold in range(FOLDS):
                blocks.append((match, section, edges[fold], edges[fold + 1] - 1, fold))
    return pd.DataFrame(blocks, columns=["match", "section", "start", "end", "fold"])
def find_sections(camera):
    # A long take is its own section. Short takes join a neighbor, so match 5 is one mixed section
    take = (camera["position"] != camera["position"].shift()).cumsum()
    takes = camera.groupby(take).agg(position=("position", "first"), start=("frame", "min"), end=("frame", "max"))
    sections = []
    for position, start, end in takes.itertuples(index=False):
        if end - start < MIN_SECTION:
            position = "mixed"
        if not sections:
            sections.append([position, start, end])
            continue
        previous = sections[-1]
        if previous[0] == "mixed" and previous[2] - previous[1] < MIN_SECTION:
            sections[-1] = [position, previous[1], end]
        elif position in ("mixed", previous[0]):
            previous[2] = end
        else:
            sections.append([position, start, end])
    return sections
def assign_folds(photos):
    split = pd.read_csv(SPLIT)
    folds = np.zeros(len(photos), dtype=int)
    for match, blocks in split.groupby("match"):
        rows = (photos["match"] == match).to_numpy()
        block = np.searchsorted(blocks["start"], photos.loc[rows, "frame"], side="right") - 1
        folds[rows] = blocks["fold"].to_numpy()[block.clip(0)]
    return folds
def train_mask(photos, folds, fold):
    # Drops training photos closer than GAP to a test photo, on any camera of the match
    mask = folds != fold
    for match in MATCHES:
        rows = (photos["match"] == match).to_numpy()
        frames = photos.loc[rows, "frame"].to_numpy()
        test_frames = np.unique(frames[folds[rows] == fold])
        after = np.searchsorted(test_frames, frames)
        to_next = np.abs(frames - test_frames[after.clip(max=len(test_frames) - 1)])
        to_previous = np.abs(frames - test_frames[(after - 1).clip(0)])
        mask[rows] &= np.minimum(to_next, to_previous) >= GAP
    return mask
