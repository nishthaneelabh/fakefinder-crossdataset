"""Export the simplified 8-feature Logistic Regression used by the website (docs/index.html).

Prints the JSON that goes into `const M = ...` in docs/index.html.
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, cross_val_score

from fakefinder.data import load_instafake
from fakefinder.evaluate import scores, split
from fakefinder.features import add_derived_features
from fakefinder.models import SEED, make_models

FEATURES = ["log_posts", "log_followers", "log_following", "has_profile_pic", "is_private",
            "bio_length", "username_length", "username_digit_share"]

df = add_derived_features(load_instafake())
X_tr, X_te, y_tr, y_te = split(df, FEATURES)
model = make_models()["Logistic Regression"]
cv = cross_val_score(model, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="f1")
model.fit(X_tr, y_tr)
sc, lr = model.named_steps["scale"], model.named_steps["model"]
print(json.dumps({"features": FEATURES, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
                  "coef": lr.coef_[0].round(6).tolist(), "intercept": round(float(lr.intercept_[0]), 6)}))
print("test:", {k: round(v, 3) for k, v in scores(model, X_te, y_te).items()}, "cv F1:", round(cv.mean(), 3), file=sys.stderr)
