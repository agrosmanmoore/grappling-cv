import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from dataset import ANNOTATIONS
from evaluate import BLOCK
from plots import BLUE, ORANGE
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
# These cameras have a third of the resolution of the others
BLURRY_VIDEOS = [2, 5, 8, 10, 13, 15]
MARGIN = 0.2
ASPECT = 0.75
def show_errors(results, columns, photos, poses, scenes=20):
    rows = pd.Series(range(len(photos)), index=photos["image"])
    chosen = pick_scenes(results, columns, scenes).to_dict("records")
    for start in range(0, len(chosen), 2):
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.4), dpi=60, layout="constrained")
        for ax in axes:
            ax.axis("off")
        for ax, scene in zip(axes, chosen[start:start + 2]):
            draw_scene(ax, scene["image"], poses[rows[scene["image"]]])
            ax.set_title(f"{scene['position']}, predicted {scene[columns[-1]]}", fontsize=20)
        if start == 0:
            athletes = [Line2D([], [], color=BLUE, linewidth=4, label="athlete 1"), Line2D([], [], color=ORANGE, linewidth=4, label="athlete 2")]
            axes[0].legend(handles=athletes, loc="upper left", fontsize=15)
        plt.show()
def pick_scenes(results, columns, scenes):
    # Two scenes for each of the positions that fail most, with different wrong answers and at least one 10 second block between them
    wrong = results[results[columns].ne(results["position"], axis=0).all(axis=1) & ~results["video"].isin(BLURRY_VIDEOS)]
    wrong = wrong.assign(moment=wrong["frame"] // BLOCK).sort_values(["frame", "video"])
    chosen = []
    for position in wrong["position"].value_counts().index[:scenes // 2]:
        mistakes = wrong[wrong["position"] == position]
        for answer in mistakes[columns[-1]].value_counts().index[:2]:
            scene = mistakes[mistakes[columns[-1]] == answer]
            for other in chosen:
                scene = scene[(scene["match"] != other["match"]) | ((scene["moment"] - other["moment"]).abs() > 1)]
            if scene.empty:
                continue
            worst = scene[scene["moment"] == scene["moment"].mode()[0]]
            chosen.append(worst.iloc[len(worst) // 2])
    return pd.DataFrame(chosen)
def draw_scene(ax, name, pose):
    image = plt.imread(find_photo(name))
    ax.imshow(image)
    for athlete, color in zip(pose, [BLUE, ORANGE]):
        for a, b in SKELETON:
            ax.plot(athlete[[a, b], 0], athlete[[a, b], 1], color="white", linewidth=6)
            ax.plot(athlete[[a, b], 0], athlete[[a, b], 1], color=color, linewidth=3.5)
    low, high = np.nanmin(pose[..., :2], axis=(0, 1)), np.nanmax(pose[..., :2], axis=(0, 1))
    x, y = (low + high) / 2
    width = max(high[0] - low[0], (high[1] - low[1]) / ASPECT) * (0.5 + MARGIN)
    ax.set_xlim(max(x - width, 0), min(x + width, image.shape[1]))
    ax.set_ylim(min(y + width * ASPECT, image.shape[0]), max(y - width * ASPECT, 0))
def find_photo(name):
    # The zip can leave an extra images folder inside the first one
    folder = ANNOTATIONS.parent / "images"
    for path in [folder / f"{name}.jpg", folder / "images" / f"{name}.jpg"]:
        if path.exists():
            return path
    raise FileNotFoundError(f"{name}.jpg is not in {folder}")
 