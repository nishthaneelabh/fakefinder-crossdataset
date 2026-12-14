"""Review 3 work that does not need the Indian labels, plus the Indian-feature test.

1. Hyperparameter tuning for Random Forest and XGBoost (cross-validated search)
2. Per-account SHAP case studies: a caught fake, a missed fake, a wrongly flagged real account
3. Indian-feature test (objective O2): runs automatically once data/indian/indian_accounts.csv
   has 50+ agreed labels

Usage (from the project folder):
    python scripts/review3_extras.py
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score

from fakefinder.data import LABEL, load_indian, load_instafake
from fakefinder.evaluate import scores, split
from fakefinder.features import FEATURE_SETS, READABLE, add_derived_features
from fakefinder.models import SEED, make_models

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

SPACES = {
    "Random Forest": {
        "model__n_estimators": randint(150, 600),
        "model__max_depth": [None, 4, 6, 8, 12, 16],
        "model__min_samples_leaf": randint(1, 6),
        "model__max_features": ["sqrt", "log2", 0.5, 0.8],
    },
    "XGBoost": {
        "model__n_estimators": randint(150, 600),
        "model__max_depth": randint(2, 8),
        "model__learning_rate": uniform(0.01, 0.2),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__min_child_weight": randint(1, 8),
    },
}


def tune(df, feats, n_iter=40):
    X_tr, X_te, y_tr, y_te = split(df, feats)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, best_models = [], {}
    for name, space in SPACES.items():
        base = make_models()[name]
        default_cv = cross_val_score(base, X_tr, y_tr, cv=cv, scoring="f1").mean()
        search = RandomizedSearchCV(base, space, n_iter=n_iter, scoring="f1", cv=cv,
                                    random_state=SEED, n_jobs=2, refit=True)
        search.fit(X_tr, y_tr)
        best_models[name] = search.best_estimator_
        rows.append({"model": name, "default_cv_f1": default_cv, "tuned_cv_f1": search.best_score_,
                     **{f"tuned_test_{k}": v for k, v in scores(search.best_estimator_, X_te, y_te).items()},
                     "best_params": {k.replace("model__", ""): (round(v, 4) if isinstance(v, float) else v)
                                     for k, v in search.best_params_.items()}})
        print(f"{name}: CV F1 {default_cv:.3f} -> {search.best_score_:.3f}")
    return pd.DataFrame(rows), best_models, (X_tr, X_te, y_tr, y_te)


def case_studies(pipe, X_te, y_te, name):
    """SHAP waterfall plots for three instructive test accounts."""
    model = pipe.named_steps["model"]
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = y_te.to_numpy()
    picks = {}
    tp = np.where((y == 1) & (pred == 1))[0]
    fn = np.where((y == 1) & (pred == 0))[0]
    fp = np.where((y == 0) & (pred == 1))[0]
    if len(tp): picks["caught_fake"] = tp[np.argmax(proba[tp])]
    if len(fn): picks["missed_fake"] = fn[np.argmax(proba[fn])]
    if len(fp): picks["false_alarm"] = fp[np.argmax(proba[fp])]
    explainer = shap.TreeExplainer(model)
    Xr = X_te.rename(columns=READABLE)
    out = {}
    titles = {"caught_fake": "Fake account, correctly caught", "missed_fake": "Fake account the model missed",
              "false_alarm": "Real account wrongly flagged"}
    for key, i in picks.items():
        ex = explainer(X_te.iloc[[i]])
        vals = ex.values[0, :, 1] if ex.values.ndim == 3 else ex.values[0]
        base = ex.base_values[0, 1] if np.ndim(ex.base_values) == 2 else ex.base_values[0]
        e = shap.Explanation(values=vals, base_values=base, data=Xr.iloc[i].to_numpy(), feature_names=list(Xr.columns))
        plt.figure()
        shap.plots.waterfall(e, max_display=8, show=False)
        plt.title(f"{titles[key]} (P(fake) = {proba[i]:.2f})", loc="left", fontsize=11)
        plt.tight_layout(); plt.savefig(FIG / f"case_{key}.png", dpi=200, bbox_inches="tight"); plt.close()
        raw = X_te.iloc[i][["posts", "followers", "following", "has_profile_pic", "bio_length",
                            "username_length", "username_digits"]].to_dict()
        out[key] = {"p_fake": round(float(proba[i]), 3), "true_label": int(y[i]), "profile": raw}
    return out


def indian_feature_test(global_df):
    """O2: does adding the India-specific features improve detection on Indian accounts?"""
    indian = load_indian()
    if indian is None:
        return "pending: fewer than 50 agreed Indian labels"
    indian = add_derived_features(indian)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for fs in ["raw+derived", "raw+derived+indian"]:
        for name in ["Random Forest", "XGBoost", "Logistic Regression"]:
            f1 = cross_val_score(make_models()[name], indian[FEATURE_SETS[fs]], indian[LABEL], cv=cv, scoring="f1")
            rows.append({"features": fs, "model": name, "cv_f1_mean": f1.mean(), "cv_f1_std": f1.std()})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(RES / "indian_feature_test.csv", index=False)
    return t.round(4).to_dict("records")


def main():
    df = add_derived_features(load_instafake())
    feats = FEATURE_SETS["raw+derived"]
    table, tuned, (X_tr, X_te, y_tr, y_te) = tune(df, feats)
    table.to_json(RES / "tuning.json", orient="records", indent=2)
    best_name = table.sort_values("tuned_cv_f1", ascending=False).iloc[0]["model"]
    best = tuned[best_name]
    joblib.dump({"model": best, "features": feats, "name": f"{best_name} (tuned)"}, ROOT / "models" / "best_model.joblib")
    cases = case_studies(best, X_te, y_te, best_name)
    out = {"tuning": json.loads(table.to_json(orient="records")), "best_tuned_model": best_name,
           "case_studies": cases, "indian_feature_test": indian_feature_test(df)}
    (RES / "review3_results.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str)[:2500])


if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    main()
