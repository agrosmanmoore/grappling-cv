import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from judge import METHODS, TIE, comparison_key
from photos import SEED, present_athletes, row_index

OUTCOMES = [METHODS[0], TIE, METHODS[1]]
SHARE = f"{METHODS[1]} win %"


def judged_athletes(votes, comparisons, df):
    row_of = row_index(df)
    rows = []
    for comparison in comparisons:
        key = comparison_key(comparison)
        if key not in votes:
            continue
        i = row_of[comparison["image"]]
        rows.append({"image": comparison["image"], "athlete": comparison["athlete"], "position": df["position"].iat[i].rstrip("12").replace("_", " "), "stretch": (int(df["match"].iat[i]), int(df["frame"].iat[i] // 300)), "winner": votes[key]["winner"]})
    return pd.DataFrame(rows, columns=["image", "athlete", "position", "stretch", "winner"])


def win_share(table, rounds=2000):
    # Share of non-tie votes won by SAM + PMPose, with a bootstrap over 10-second stretches of the same match
    counts = pd.DataFrame({"stretch": table["stretch"], "won": table["winner"] == METHODS[1], "decided": table["winner"] != TIE}).groupby("stretch")[["won", "decided"]].sum().to_numpy(dtype=float)
    if counts[:, 1].sum() == 0:
        return np.nan, np.nan, np.nan
    draws = np.random.default_rng(SEED).integers(len(counts), size=(rounds, len(counts)))
    totals = counts[draws].sum(axis=1)
    decided = totals[:, 1] > 0
    low, high = np.percentile(totals[decided, 0] / totals[decided, 1] * 100, [2.5, 97.5])
    return counts[:, 0].sum() / counts[:, 1].sum() * 100, low, high


def conclusion(low, high):
    if low > 50:
        return f"{METHODS[1]} wins"
    if high < 50:
        return f"{METHODS[0]} wins"
    return "Not enough evidence to choose one"


def outcome_row(part):
    counts = part["winner"].value_counts()
    share, low, high = win_share(part)
    return {"athletes": len(part), **{f"{name} wins": counts.get(name, 0) for name in METHODS}, "ties": counts.get(TIE, 0), SHARE: share, "low": low, "high": high, "conclusion": conclusion(low, high)}


def summarize(table):
    return pd.DataFrame.from_dict({"All athletes": outcome_row(table)}, orient="index")


def by_position(table):
    rows = {position: outcome_row(part) for position, part in table.groupby("position")}
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("athletes", ascending=False)


def plot_by_position(table):
    counts = pd.crosstab(table["position"], table["winner"]).reindex(columns=OUTCOMES, fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(11, 6))
    rows = np.arange(len(counts))
    start = np.zeros(len(counts))
    for outcome, color in zip(OUTCOMES, ["#f47230", "#c2c2c2", "#257de0"]):
        ax.barh(rows, counts[outcome], left=start, color=color, label="Tie" if outcome == TIE else outcome)
        start += counts[outcome]
    ax.set_yticks(rows, counts.index)
    ax.set_xlabel("Athletes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    plt.show()


def missing_skeletons(selection, poses, df, vicos):
    present, row_of = present_athletes(vicos), row_index(df)
    vicos_missing = np.array([~present[row_of[image]] for image in selection])
    pmpose_missing = np.array([[p is None for p in poses[image]] for image in selection])
    counts = {METHODS[0]: vicos_missing.sum(), METHODS[1]: pmpose_missing.sum(), "Both methods": (vicos_missing & pmpose_missing).sum()}
    return pd.DataFrame({"missing skeletons": counts, "athletes": vicos_missing.size})


def examples(table, count=2):
    rng = np.random.default_rng(SEED)
    chosen = {}
    for name in METHODS:
        won = table[table["winner"] == name]
        for _, row in won.iloc[rng.permutation(len(won))[:count]].iterrows():
            chosen[row["image"]] = f"athlete {row['athlete']}, {name} won"
    return chosen
