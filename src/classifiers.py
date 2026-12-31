from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
def make_logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
def make_boosting():
    return HistGradientBoostingClassifier(max_iter=150, class_weight="balanced", early_stopping=False, random_state=0)
MODELS = {"logistic": make_logistic, "boosting": make_boosting}
