import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
def plot_f1(scores, first, second):
    scores = scores.sort_values(second)
    rows = range(len(scores))
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.hlines(rows, scores[[first, second]].min(axis=1), scores[[first, second]].max(axis=1), color=GRAY, linewidth=2)
    ax.scatter(scores[first], rows, s=70, color=ORANGE, label=first, zorder=3)
    ax.scatter(scores[second], rows, s=70, color=BLUE, label=second, zorder=3)
    ax.set_yticks(rows, scores.index)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1")
    ax.set_title("F1 per position", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()
def plot_confusion(confusion, title):
    ticks = range(len(confusion))
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(confusion, cmap=BLUES, vmin=0, vmax=100)
    for i, j in np.argwhere(confusion.to_numpy() >= 1):
        value = confusion.iat[i, j]
        ax.text(j, i, f"{value:.0f}", ha="center", va="center", color="white" if value > 55 else "#191919")
    ax.set_xticks(ticks, confusion.columns, rotation=60, ha="right")
    ax.set_yticks(ticks, confusion.index)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")
    ax.set_title(f"{title}: predicted positions (% of each row)", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()
