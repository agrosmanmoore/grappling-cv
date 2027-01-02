import warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
from classifiers import make_boosting
from dataset import FPS, load_annotations, make_features
from evaluate import macro_f1
from split import FOLDS, assign_folds, train_mask
from train import RESULTS, STRIDE
# The window is centered on the photo, so it also looks 1.5 seconds ahead
WINDOW = 3 * FPS
MAX_CUT = 10
SEEDS = 3
EPOCHS = 8
BATCH = 256
MODELS = ["photo", "photo_average", "both_sides", "both_sides_average", "network", "combined"]
LEFT_RIGHT = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
class TemporalNet(nn.Module):
    def __init__(self, features, positions, hidden=64):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(features, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.3))
        self.motion = nn.Sequential(nn.Conv1d(hidden, hidden, 5, padding=2), nn.ReLU(), nn.Dropout(0.3), nn.Conv1d(hidden, hidden, 5, padding=2), nn.ReLU())
        self.position = nn.Sequential(nn.Dropout(0.4), nn.Linear(2 * hidden, positions))
    def forward(self, windows):
        steps = self.pose(windows)
        steps = steps + self.motion(steps.transpose(1, 2)).transpose(1, 2)
        return self.position(torch.cat([steps[:, steps.shape[1] // 2], steps.mean(dim=1)], dim=1))
def get_temporal_predictions(name, annotations):
    # Trains again when the skeletons are newer than the saved predictions
    path = RESULTS / f"{name}_temporal.csv"
    if not path.exists() or path.stat().st_mtime < annotations.stat().st_mtime:
        photos, poses = load_annotations(annotations)
        kept = (photos["frame"] % STRIDE == 0).to_numpy()
        RESULTS.mkdir(exist_ok=True)
        cross_validate(photos[kept].reset_index(drop=True), poses[kept]).to_csv(path, index=False)
    return pd.read_csv(path, dtype={"image": str})
def cross_validate(photos, poses):
    folds = assign_folds(photos)
    windows = make_windows(photos, folds)
    positions, labels = np.unique(photos["position"].to_numpy(dtype=object), return_inverse=True)
    views = make_views(poses, labels, swap_labels(positions))
    shape = (len(photos), len(positions))
    photo, both_sides, networks = np.zeros(shape), np.zeros(shape), np.zeros((SEEDS, *shape))
    for fold in range(FOLDS):
        print(f"Training fold {fold + 1} of {FOLDS}", flush=True)
        train, test = train_mask(photos, folds, fold), folds == fold
        photo[test] = predict_boosting(views[:1], train, test)
        both_sides[test] = predict_boosting(views, train, test)
        for seed in range(SEEDS):
            networks[seed][test] = predict_network(views, windows, train, test, len(positions), seed)
    average = both_sides[windows].mean(axis=1)
    network = networks.mean(axis=0)
    scores = [photo, photo[windows].mean(axis=1), both_sides, average, network, (average + network) / 2]
    results = photos.assign(fold=folds)
    for column, probabilities in zip([*MODELS, *seed_columns()], [*scores, *networks]):
        results[column] = positions[probabilities.argmax(axis=1)]
    return results
def make_windows(photos, folds):
    # Row of the closest photo at each step. A window never leaves its camera, its take or its fold, and repeats the last photo at the edges
    frames, videos = photos["frame"].to_numpy(), photos["video"].to_numpy()
    breaks = (np.diff(videos) != 0) | (np.diff(frames) > MAX_CUT) | (np.diff(folds) != 0)
    take = np.concatenate([[0], np.cumsum(breaks)])
    first, last = np.searchsorted(take, take, side="left"), np.searchsorted(take, take, side="right") - 1
    order = take * (frames.max() + WINDOW + 1) + frames
    windows = []
    for offset in range(-(WINDOW // 2), WINDOW // 2 + 1, STRIDE):
        after = np.searchsorted(order, order + offset).clip(first, last)
        before = (after - 1).clip(first, last)
        wanted = frames + offset
        windows.append(np.where(np.abs(frames[after] - wanted) <= np.abs(frames[before] - wanted), after, before))
    return np.stack(windows, axis=1)
def swap_labels(positions):
    # mount1 with the athletes exchanged is mount2
    other = {"1": "2", "2": "1"}
    row = {position: i for i, position in enumerate(positions)}
    return np.array([row[position[:-1] + other[position[-1]]] if position[-1] in other else i for i, position in enumerate(positions)])
def mirror(poses):
    flipped = poses[:, :, LEFT_RIGHT].copy()
    flipped[..., 0] *= -1
    return flipped
def make_views(poses, labels, swapped):
    # Each photo as it is, in the mirror, and both again with the athletes exchanged
    exchanged = poses[:, ::-1]
    with warnings.catch_warnings():
        # A photo without any skeleton has nothing to center
        warnings.filterwarnings("ignore", "All-NaN", RuntimeWarning)
        return [(make_features(poses), labels), (make_features(mirror(poses)), labels), (make_features(exchanged), swapped[labels]), (make_features(mirror(exchanged)), swapped[labels])]
def predict_boosting(views, train, test):
    features = np.concatenate([features[train] for features, _ in views])
    labels = np.concatenate([labels[train] for _, labels in views])
    return make_boosting().fit(features, labels).predict_proba(views[0][0][test])
def predict_network(views, windows, train, test, positions, seed):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features = torch.from_numpy(np.stack([features for features, _ in views])).to(device)
    labels = torch.from_numpy(np.stack([labels for _, labels in views])).to(device)
    windows = torch.from_numpy(windows).to(device)
    train, test = (torch.from_numpy(np.flatnonzero(mask)).to(device) for mask in (train, test))
    counts = torch.bincount(labels[:, train].flatten(), minlength=positions)
    loss = nn.CrossEntropyLoss(weight=counts.sum() / positions / counts.clamp(min=1), label_smoothing=0.1)
    model = TemporalNet(features.shape[-1], positions).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.05)
    batches = len(train.split(BATCH))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=EPOCHS * batches)
    for _ in range(EPOCHS):
        for rows in train[torch.randperm(len(train), device=device)].split(BATCH):
            view = torch.randint(len(views), (len(rows),), device=device)
            inputs = features[view[:, None], windows[rows]]
            optimizer.zero_grad()
            loss(model(inputs + 0.02 * torch.randn_like(inputs)), labels[view, rows]).backward()
            optimizer.step()
            schedule.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([model(features[0][windows[rows]]).softmax(dim=1) for rows in test.split(2048)]).cpu().numpy()
def seed_columns():
    return [f"network_{seed}" for seed in range(SEEDS)]
def seed_scores(results):
    return [round(macro_f1(results, column), 2) for column in seed_columns()]
def score_match(results, match):
    photos = results[results["match"] == match]
    return pd.Series({column: macro_f1(photos, column) for column in MODELS}, name=f"match_{match}").round(2)
