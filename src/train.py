from pathlib import Path
import pandas as pd
from classifiers import MODELS
from dataset import load_annotations, make_features
from split import FOLDS, assign_folds, train_mask
RESULTS = Path(__file__).parent.parent / "results"
# Neighboring frames are almost identical, so training uses 1 of every STRIDE
STRIDE = 5
UNSEEN_MATCH = 5
def get_predictions(name, annotations, retrain=False):
    # Trains the first time and reads the saved predictions after that
    paths = [RESULTS / f"{name}.csv", RESULTS / f"{name}_transfer.csv"]
    if retrain or not all(path.exists() for path in paths):
        photos, poses = load_annotations(annotations)
        features = make_features(poses)
        RESULTS.mkdir(exist_ok=True)
        cross_validate(photos, features).to_csv(paths[0], index=False)
        predict_unseen_match(photos, features).to_csv(paths[1], index=False)
    return [pd.read_csv(path, dtype={"image": str}) for path in paths]
def cross_validate(photos, features):
    # Every photo is predicted by the models that did not see its time block
    folds = assign_folds(photos)
    parts = []
    for fold in range(FOLDS):
        print(f"Training fold {fold + 1} of {FOLDS}", flush=True)
        parts.append(fit_predict(photos, features, train_mask(photos, folds, fold), folds == fold))
    return pd.concat(parts).sort_index().assign(fold=folds)
def predict_unseen_match(photos, features):
    # Tests only the positions that the other matches also have
    print(f"Training without match {UNSEEN_MATCH}", flush=True)
    unseen = (photos["match"] == UNSEEN_MATCH).to_numpy()
    shared = photos["position"].isin(photos.loc[~unseen, "position"]).to_numpy()
    return fit_predict(photos, features, ~unseen, unseen & shared)
def fit_predict(photos, features, train, test):
    train = train & (photos["frame"] % STRIDE == 0).to_numpy()
    position = photos["position"].to_numpy(dtype=object)
    predictions = photos[test].copy()
    for name, make_model in MODELS.items():
        model = make_model().fit(features[train], position[train])
        predictions[name] = model.predict(features[test])
    return predictions
