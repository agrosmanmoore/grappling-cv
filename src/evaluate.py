import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from classifiers import MODELS
from dataset import FPS
BLOCK = 10 * FPS
def merge_runs(tables):
    # Keeps the photos present in every run, with one column per run and model
    merged = None
    for run, table in tables.items():
        table = table.rename(columns={name: f"{run} {name}" for name in [*MODELS, "both"]})
        predictions = ["image", f"{run} both", *(f"{run} {name}" for name in MODELS)]
        merged = table if merged is None else merged.merge(table[predictions], on="image")
    merged["both"] = merged[[f"{run} both" for run in tables]].all(axis=1)
    return merged
def model_columns(runs):
    return [f"{run} {name}" for run in runs for name in MODELS]
def macro_f1(photos, column):
    return f1_score(photos["position"], photos[column], labels=photos["position"].unique(), average="macro", zero_division=0)
def summarize(results, columns):
    # any_athlete ignores the 1 or 2 at the end of the label
    any_athlete = results[["position", *columns]].replace(r"[12]$", "", regex=True)
    low, high = bootstrap_interval(results, columns)
    rows = {}
    for i, column in enumerate(columns):
        folds = [macro_f1(fold, column) for _, fold in results.groupby("fold")]
        rows[column] = {
            "macro_f1": macro_f1(results, column),
            "low": low[i],
            "high": high[i],
            "worst_fold": min(folds),
            "best_fold": max(folds),
            "both_athletes": macro_f1(results[results["both"]], column),
            "one_missing": macro_f1(results[~results["both"]], column),
            "any_athlete": macro_f1(any_athlete, column),
        }
    return pd.DataFrame(rows).T.round(2)
def bootstrap_interval(results, columns, rounds=500):
    # Resamples 10 second blocks with all cameras together, because neighboring photos are not independent
    labels, truth = np.unique(results["position"].to_numpy(dtype=object), return_inverse=True)
    block = results.groupby(["match", "position", results["frame"] // BLOCK]).ngroup().to_numpy()
    block_label = np.zeros(block.max() + 1, dtype=int)
    block_label[block] = truth
    counts = np.zeros((len(columns), len(block_label), len(labels), len(labels) + 1))
    for i, column in enumerate(columns):
        predicted = pd.Categorical(results[column], categories=labels).codes
        np.add.at(counts[i], (block, truth, predicted), 1)
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(rounds):
        weight = np.zeros(len(block_label))
        for label in range(len(labels)):
            blocks = np.where(block_label == label)[0]
            np.add.at(weight, rng.choice(blocks, len(blocks)), 1)
        confusion = np.einsum("b,mbij->mij", weight, counts)
        hits = np.diagonal(confusion, axis1=1, axis2=2)
        scores.append((2 * hits / (confusion.sum(axis=2) + confusion[:, :, :-1].sum(axis=1))).mean(axis=1))
    return np.quantile(scores, [0.025, 0.975], axis=0)
def f1_by_position(results, columns):
    positions = sorted(results["position"].unique())
    scores = {column: f1_score(results["position"], results[column], labels=positions, average=None) for column in columns}
    return pd.DataFrame(scores, index=positions)
def confusion_percent(results, column):
    positions = sorted(results["position"].unique())
    table = pd.crosstab(results["position"], results[column], normalize="index") * 100
    return table.reindex(index=positions, columns=positions, fill_value=0)
def compare_unseen_match(results, unseen, columns):
    # same_photos_cv scores the same photos when part of that match was in training
    seen = results[results["image"].isin(unseen["image"])]
    rows = {column: {"unseen_match": macro_f1(unseen, column), "same_photos_cv": macro_f1(seen, column)} for column in columns}
    return pd.DataFrame(rows).T.round(2)
