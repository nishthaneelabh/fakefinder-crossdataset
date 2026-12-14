"""The five models compared in FakeFinder (objective O3).

Each model is wrapped in an imbalanced-learn Pipeline so that SMOTE only
ever sees training data, including inside cross-validation folds.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

SEED = 42


def make_models(use_smote=True):
    def pipe(model, scale=False):
        steps = []
        if scale:
            steps.append(("scale", StandardScaler()))
        if use_smote:
            steps.append(("smote", SMOTE(random_state=SEED)))
        steps.append(("model", model))
        return Pipeline(steps)

    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=2000, random_state=SEED), scale=True),
        "Decision Tree": pipe(DecisionTreeClassifier(max_depth=6, random_state=SEED)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        "XGBoost": pipe(XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                      subsample=0.9, colsample_bytree=0.9,
                                      eval_metric="logloss", random_state=SEED, n_jobs=2)),
        "MLP": pipe(MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000,
                                  early_stopping=True, random_state=SEED), scale=True),
    }
