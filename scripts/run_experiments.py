"""Run every Review 2 experiment and save tables and charts to results/.

Usage (from the project folder):
    python scripts/run_experiments.py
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
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from fakefinder.data import load_instafake, load_indian, labeller_agreement, INDIAN_CSV
from fakefinder.evaluate import compare_models, generalization_experiment
from fakefinder.features import FEATURE_SETS, READABLE, add_derived_features

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, ACCENT, QUIET = "#1C1C1E", "#D6453D", "#B9B6BF"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def main():
    df = add_derived_features(load_instafake())
    summary = {"dataset": {"rows": len(df), "fake": int(df.is_fake.sum()), "real": int((1 - df.is_fake).sum())}}
    print(f"InstaFake: {len(df)} accounts, {df.is_fake.sum()} fake")
    feats = FEATURE_SETS["raw+derived"]

    # 1. Main model comparison (O3)
    table, fitted, (X_tr, X_te, y_tr, y_te) = compare_models(df, feats)
    table = table.sort_values("f1", ascending=False)
    table.round(4).to_csv(RES / "model_comparison.csv", index=False)
    print(table.round(3).to_string(index=False))
    summary["model_comparison"] = table.round(4).to_dict("records")
    best = table.iloc[0]["model"]

    # 2. Ablations: does SMOTE help? do the derived features help?
    abl = []
    for label, fs, sm in [("raw features, SMOTE", "raw", True),
                          ("raw + derived, no SMOTE", "raw+derived", False),
                          ("raw + derived, SMOTE (main)", "raw+derived", True)]:
        t, _, _ = compare_models(df, FEATURE_SETS[fs], use_smote=sm)
        for _, r in t.iterrows():
            abl.append({"setting": label, "model": r["model"], "f1": r["f1"], "recall": r["recall"], "roc_auc": r["roc_auc"]})
    abl = pd.DataFrame(abl)
    abl.round(4).to_csv(RES / "ablation.csv", index=False)
    summary["ablation"] = abl.round(4).to_dict("records")

    # 3. Charts
    order = table.sort_values("f1")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = [ACCENT if m == best else QUIET for m in order["model"]]
    ax.barh(order["model"], order["f1"], color=colors)
    for y, v in enumerate(order["f1"]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", color=INK)
    ax.set_xlim(0, 1.05); ax.set_xlabel("F1 score on held-out test set")
    ax.set_title("Model comparison on InstaFake (fake vs real)", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, model in fitted.items():
        palette = {"Logistic Regression": "#4C72B0", "Decision Tree": "#DD8452", "Random Forest": "#55A868",
                   "XGBoost": "#8172B3", "MLP": "#937860"}
        kw = {"color": ACCENT, "lw": 2.6} if name == best else {"color": palette[name], "lw": 1.2}
        RocCurveDisplay.from_estimator(model, X_te, y_te, ax=ax, name=name, curve_kwargs=kw)
    ax.plot([0, 1], [0, 1], ls="--", color=QUIET, lw=1)
    ax.set_title("ROC curves", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "roc_curves.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay.from_estimator(fitted[best], X_te, y_te, display_labels=["Real", "Fake"],
                                          cmap="Reds", colorbar=False, ax=ax)
    ax.set_title(f"{best}: confusion matrix", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png", dpi=200); plt.close(fig)

    # 4. SHAP preview on the best tree model (O5, started early)
    tree_name = best if best in ("XGBoost", "Random Forest", "Decision Tree") else "XGBoost"
    tree = fitted[tree_name].named_steps["model"]
    Xs = X_te.rename(columns=READABLE)
    sv = shap.TreeExplainer(tree).shap_values(X_te)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    plt.figure()
    shap.summary_plot(sv, Xs, show=False, max_display=12, plot_size=(7, 4.6))
    plt.title(f"SHAP: what pushes {tree_name} towards 'fake'", loc="left", fontsize=11)
    plt.tight_layout(); plt.savefig(FIG / "shap_summary.png", dpi=200); plt.close()
    imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
    summary["shap_top_features"] = imp.head(6).round(4).to_dict()

    # 5. Save the best model for the web app
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": fitted[best], "features": feats, "name": best}, ROOT / "models" / "best_model.joblib")

    # 6. Indian data: labeller agreement and the generalization experiment (O1, O4)
    indian = load_indian()
    if indian is None:
        summary["generalization"] = "pending: fewer than 50 agreed Indian labels in data/indian/indian_accounts.csv"
        print("Generalization experiment: waiting for Indian data.")
    else:
        kappa, n = labeller_agreement()
        summary["labeller_agreement"] = {"cohens_kappa": round(kappa, 3), "rows": n}
        indian = add_derived_features(indian)
        gen = generalization_experiment(df, indian, feats)
        gen.round(4).to_csv(RES / "generalization.csv", index=False)
        summary["generalization"] = gen.round(4).to_dict("records")
        print(gen.round(3).to_string(index=False))

    summary["best_model"] = best
    (RES / "results.json").write_text(json.dumps(summary, indent=2))
    print("Saved results to", RES)


if __name__ == "__main__":
    main()
