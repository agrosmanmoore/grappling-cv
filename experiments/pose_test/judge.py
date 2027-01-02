import ctypes
import json
import os
import cv2
import numpy as np
from photos import BONES, OUT, SEED, present_athletes, read_photo, row_index

METHODS = ["ViCoS", "SAM + PMPose"]
TIE = "tie"
COMPARISONS_FILE = OUT / "comparisons_by_athlete.json"
VOTES_FILE = OUT / "preferences_by_athlete.json"
TARGET = 200
REFERENCE_GAP = 300
REFERENCE_POOL = 20
CLEAR_OVERLAP = 0.3
# Matches 4 to 6 (videos 09 to 15), where athlete 1 wears red
RED_MATCHES = (3, 4, 5)
TOP, GAP = 190, 12
# BGR colors: left side of the body, right side, and the bones that join both sides
LEFT, RIGHT, MIDDLE = (48, 114, 244), (60, 220, 60), (235, 235, 235)
BOX = (0, 230, 255)


def comparison_key(comparison):
    return f"{comparison['image']}:{comparison['athlete']}"


def athlete_poses(comparison, poses, row_of, vicos):
    a = comparison["athlete"] - 1
    return {METHODS[0]: vicos[row_of[comparison["image"]], a].astype(float), METHODS[1]: np.asarray(poses[comparison["image"]][a], dtype=float)}


def athlete_overlap(df, vicos, excluded):
    # Share of the smaller athlete box covered by the other one; infinite where a photo cannot be a reference
    points = np.nan_to_num(vicos[:, :, :, :2])
    low, high = points.min(axis=2), points.max(axis=2)
    shared = np.clip(np.minimum(high[:, 0], high[:, 1]) - np.maximum(low[:, 0], low[:, 1]), 0, None).prod(axis=1)
    overlap = shared / np.maximum((high - low).prod(axis=2).min(axis=1), 1)
    usable = present_athletes(vicos).all(axis=1) & ~df["image"].isin(excluded).to_numpy()
    return np.where(usable, overlap, np.inf)


def pick_reference(df, overlap, i, rng):
    far = np.isfinite(overlap) & (df["match"] == df["match"].iat[i]).to_numpy() & ((df["frame"] - df["frame"].iat[i]).abs() > REFERENCE_GAP).to_numpy()
    same_camera = (df["video"] == df["video"].iat[i]).to_numpy()
    clear = overlap <= CLEAR_OVERLAP
    # Same camera with the athletes apart, then another camera of the match with the athletes apart, then any photo
    pool = next((np.flatnonzero(m) for m in (far & same_camera & clear, far & ~same_camera & clear, far & same_camera, far) if m.any()), None)
    if pool is None:
        return None
    clearest = pool[np.argsort(overlap[pool], kind="stable")[:REFERENCE_POOL]]
    return str(df["image"].iat[rng.choice(clearest)])


def build_comparisons(selection, poses, df, vicos, target=TARGET, seed=SEED):
    rng = np.random.default_rng(seed)
    row_of, present = row_index(df), present_athletes(vicos)
    options = {image: [a for a in (1, 2) if present[row_of[image], a - 1] and poses[image][a - 1] is not None] for image in selection}
    chosen = [(image, int(rng.choice(options[image]))) for image in selection if options[image]]
    if len(chosen) < target:
        taken = set(chosen)
        second = [(str(image), a) for image in rng.permutation([image for image in selection if len(options[image]) == 2]) for a in options[image] if (str(image), a) not in taken]
        chosen += second[:target - len(chosen)]
    if len(chosen) < target:
        print(f"Only {len(chosen)} athletes have a skeleton in both methods, fewer than {target}")
    overlap = athlete_overlap(df, vicos, set(selection))
    comparisons = []
    for image, athlete in chosen[:target]:
        left = METHODS[int(rng.integers(2))]
        comparisons.append({"image": image, "athlete": athlete, "left": left, "reference": pick_reference(df, overlap, row_of[image], rng)})
    return comparisons


def load_comparisons(selection, poses, df, vicos, file=COMPARISONS_FILE):
    if not file.exists():
        file.write_text(json.dumps(build_comparisons(selection, poses, df, vicos), indent=1))
    return json.loads(file.read_text())


def load_votes(file=VOTES_FILE):
    return json.loads(file.read_text()) if file.exists() else {}


def winner(comparison, key):
    left = comparison["left"]
    return {"1": left, "2": METHODS[1 - METHODS.index(left)], "3": TIE}[key]


def bone_color(s, e):
    if s % 2 and e % 2:
        return LEFT
    if not s % 2 and not e % 2:
        return RIGHT
    return MIDDLE


def draw_pose(panel, pose, origin, zoom):
    points = ((pose[:, :2] - origin) * zoom).round().astype(int)
    for s, e in BONES:
        cv2.line(panel, tuple(points[s]), tuple(points[e]), (0, 0, 0), 4, cv2.LINE_AA)
    for s, e in BONES:
        cv2.line(panel, tuple(points[s]), tuple(points[e]), bone_color(s, e), 2, cv2.LINE_AA)
    for j in range(5, 17):
        cv2.circle(panel, tuple(points[j]), 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(panel, tuple(points[j]), 3, LEFT if j % 2 else RIGHT, -1, cv2.LINE_AA)


def square_box(points, shape, margin=0.3):
    low, high = points.min(axis=0), points.max(axis=0)
    side = min((high - low).max() * (1 + 2 * margin) + 20, shape[0], shape[1])
    center = (low + high) / 2
    start = np.clip(center - side / 2, 0, [shape[1] - side, shape[0] - side])
    return start, side


def athlete_panels(photo, pair, size):
    start, side = square_box(np.concatenate([pose[5:17, :2] for pose in pair]), photo.shape)
    x0, y0 = start.astype(int)
    crop = photo[y0:y0 + int(side), x0:x0 + int(side)]
    zoom = size / crop.shape[1]
    bare = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    drawn = []
    for pose in pair:
        panel = bare.copy()
        draw_pose(panel, pose, (x0, y0), zoom)
        drawn.append(panel)
    return drawn, bare


def reference_view(photo, pair, athlete, height, max_width):
    boxes = [np.concatenate([pose[:, :2].min(axis=0), pose[:, :2].max(axis=0)]) for pose in pair]
    union = np.concatenate([np.minimum(boxes[0][:2], boxes[1][:2]), np.maximum(boxes[0][2:], boxes[1][2:])])
    pad = 0.3 * (union[2:] - union[:2]).max()
    x0, y0 = np.maximum(union[:2] - pad, 0).astype(int)
    x1, y1 = np.minimum(union[2:] + pad, [photo.shape[1], photo.shape[0]]).astype(int)
    zoom = min(height / (y1 - y0), max_width / (x1 - x0))
    view = cv2.resize(photo[y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    box = boxes[athlete - 1]
    low = ((box[:2] - [x0, y0]) * zoom - 4).round().astype(int)
    high = ((box[2:] - [x0, y0]) * zoom + 4).round().astype(int)
    cv2.rectangle(view, tuple(low), tuple(high), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.rectangle(view, tuple(low), tuple(high), BOX, 2, cv2.LINE_AA)
    return view


def work_area():
    try:
        user = ctypes.windll.user32
        rect = (ctypes.c_long * 4)()
        user.SystemParametersInfoW(48, 0, rect, 0)
        return rect[2] - rect[0], rect[3] - rect[1] - 3 * user.GetSystemMetrics(4)
    except (AttributeError, OSError):
        return 1366, 700


def panel_size():
    width, height = work_area()
    return int(min((0.95 * width - GAP) / 2, height - TOP))


class Judge:
    def __init__(self, comparisons, poses, df, vicos, file=VOTES_FILE):
        self.comparisons, self.poses, self.vicos, self.file = comparisons, poses, vicos, file
        self.df, self.row_of = df, row_index(df)
        self.votes = load_votes(file)
        self.hidden = False
        self.size = panel_size()
        self.cache = {}

    @property
    def current(self):
        return next((c for c in self.comparisons if comparison_key(c) not in self.votes), None)

    @property
    def shape(self):
        return TOP + self.size, 2 * self.size + GAP

    def save(self):
        temporary = self.file.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.votes, indent=1))
        os.replace(temporary, self.file)

    def key(self, key):
        comparison = self.current
        if key in "123" and comparison is not None:
            self.votes[comparison_key(comparison)] = {"left": comparison["left"], "winner": winner(comparison, key)}
            self.save()
        elif key in "zZ" and self.votes:
            self.votes.pop(next(reversed(self.votes)))
            self.save()
        elif key in "hH":
            self.hidden = not self.hidden

    def views(self, comparison):
        key = comparison_key(comparison)
        if key not in self.cache:
            photo = cv2.cvtColor(read_photo(comparison["image"]), cv2.COLOR_RGB2BGR)
            skeletons = athlete_poses(comparison, self.poses, self.row_of, self.vicos)
            order = [comparison["left"], METHODS[1 - METHODS.index(comparison["left"])]]
            drawn, bare = athlete_panels(photo, [skeletons[name] for name in order], self.size)
            reference = None
            if comparison["reference"] is not None:
                other = cv2.cvtColor(read_photo(comparison["reference"]), cv2.COLOR_RGB2BGR)
                pair = self.vicos[self.row_of[comparison["reference"]]].astype(float)
                reference = reference_view(other, pair, comparison["athlete"], TOP - 16, int(0.45 * self.shape[1]))
            self.cache = {key: (drawn, bare, reference)}
        return self.cache[key]

    def render(self):
        canvas = np.full((*self.shape, 3), 30, dtype=np.uint8)

        def write(text, x, y, scale=0.6, color=(230, 230, 230), outline=False):
            if outline:
                cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

        comparison = self.current
        if comparison is None:
            write(f"All {len(self.comparisons)} athletes judged", 20, 40, 0.9, (255, 255, 255))
            write("Z: undo the last one   Q: save and close", 20, 76)
            return canvas
        drawn, bare, reference = self.views(comparison)
        for side, panel in enumerate(drawn):
            left = side * (self.size + GAP)
            canvas[TOP:, left:left + self.size] = bare if self.hidden else panel
            write(str(side + 1), left + 10, TOP + 34, 1.1, (255, 255, 255), True)
        done = sum(comparison_key(c) in self.votes for c in self.comparisons)
        title = f"Athlete {done + 1} of {len(self.comparisons)}" + ("   skeletons hidden" if self.hidden else "")
        write(title, 20, 36, 0.8, (255, 255, 255))
        if self.df["match"].iat[self.row_of[comparison["image"]]] in RED_MATCHES:
            width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1)[0][0]
            write("Judge: athlete in red" if comparison["athlete"] == 1 else "Judge: athlete not in red", 60 + width, 36, 0.8, BOX)
        if reference is None:
            write("No reference photo for this athlete", 20, 72)
        else:
            write("Judge the athlete in the yellow box of the photo on the right", 20, 72)
            canvas[8:8 + reference.shape[0], self.shape[1] - reference.shape[1] - 8:self.shape[1] - 8] = reference
        write("Which skeleton fits that athlete better?", 20, 104)
        write("1: left   2: right   3: tie", 20, 140)
        write("Z: undo   H: hide or show skeletons   Q: save and close", 20, 170)
        return canvas


def judge_athletes(comparisons, poses, df, vicos, file=VOTES_FILE):
    judge = Judge(comparisons, poses, df, vicos, file)
    window = "Which skeleton is better?"
    height, width = judge.shape
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, width, height)
    cv2.moveWindow(window, max((work_area()[0] - width) // 2, 0), 0)
    while True:
        cv2.imshow(window, judge.render())
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key != 255:
            judge.key(chr(key))
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    print(f"{len(judge.votes)} of {len(comparisons)} athletes judged")
    return judge.votes
