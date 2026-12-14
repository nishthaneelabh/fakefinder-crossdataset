"""Main experiment: do fake-account detectors trained on one Instagram dataset work on another?

Source: InstaFake (Akyon & Kalfaoglu, 2019), 1,194 accounts, 200 fake.
Target: Kaggle "Instagram fake spammer genuine accounts", 696 accounts, 348 fake.
Each setup is repeated over 5 random splits; results are mean and standard deviation.

Usage (from the project folder):
    python scripts/cross_dataset.py
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from fakefinder.data import LABEL, load_instafake, load_kaggle
from fakefinder.evaluate import cross_dataset_experiment
from fakefinder.features import FEATURE_SETS, READABLE, add_derived_features
from fakefinder.models import make_models

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, ACCENT, QUIET, MID = "#1C1C1E", "#D6453D", "#B9B6BF", "#6B6B76"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
MODELS = ["Random Forest", "XGBoost", "Logistic Regression"]
SEEDS = [0, 1, 2, 3, 4]
ORDER = ["in-domain", "A: source only", "A + threshold", "B: target only", "C: source + target", "reverse: target to source"]


def main():
    feats = FEATURE_SETS["cross"]
    src = add_derived_features(load_instafake())
    tgt = add_derived_features(load_kaggle())
    print(f"InstaFake: {len(src)} ({src[LABEL].sum()} fake) | Kaggle: {len(tgt)} ({tgt[LABEL].sum()} fake)")

    rows = []
    for m in MODELS:
        for s in SEEDS:
            rows += cross_dataset_experiment(src, tgt, feats, m, s)
    raw = pd.DataFrame(rows)
    raw.to_csv(RES / "cross_dataset_runs.csv", index=False)
    agg = (raw.groupby(["model", "setup"])[["precision", "recall", "f1", "roc_auc", "threshold"]]
           .agg(["mean", "std"]).round(4))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["setup"] = pd.Categorical(agg["setup"], ORDER, ordered=True)
    agg = agg.sort_values(["model", "setup"])
    agg.to_csv(RES / "cross_dataset.csv", index=False)
    print(agg[["model", "setup", "f1_mean", "f1_std", "recall_mean", "roc_auc_mean"]].to_string(index=False))

    # Figure 1: F1 by setup and model
    setups = ["in-domain", "A: source only", "A + threshold", "B: target only", "C: source + target"]
    labels = ["Same dataset\n(InstaFake)", "A: trained on\nInstaFake only", "A + re-tuned\nthreshold", "B: new dataset\nonly", "C: InstaFake +\nnew data"]
    colors = {"Random Forest": ACCENT, "XGBoost": INK, "Logistic Regression": QUIET}
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(setups)); w = 0.26
    for i, m in enumerate(MODELS):
        sub = agg[agg.model == m].set_index("setup").loc[setups]
        ax.bar(x + (i - 1) * w, sub["f1_mean"], w, yerr=sub["f1_std"], color=colors[m], label=m, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.5, 1.08); ax.set_ylabel("F1 on the new (Kaggle) dataset\n(first bar group: on InstaFake)")
    ax.set_title("Detectors lose accuracy on a new dataset; a little new data recovers it", loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=10)
    ax.grid(axis="y", color="#E6E3DF", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "cross_dataset_f1.png", dpi=200); plt.close(fig)

    # Figure 2: how the two datasets differ (dataset shift)
    shift = []
    for name, d in [("InstaFake", src), ("Kaggle", tgt)]:
        for lab, sub in [("real", d[d[LABEL] == 0]), ("fake", d[d[LABEL] == 1])]:
            shift.append({"dataset": name, "label": lab, "median_posts": sub.posts.median(), "median_followers": sub.followers.median(),
                          "median_following": sub.following.median(), "share_with_profile_pic": sub.has_profile_pic.mean(),
                          "share_private": sub.is_private.mean(), "median_bio_length": sub.bio_length.median(),
                          "mean_username_digit_share": sub.username_digit_share.mean()})
    shift = pd.DataFrame(shift).round(3)
    shift.to_csv(RES / "dataset_shift.csv", index=False)
    print(shift.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, (col, title) in zip(axes, [("median_following", "Median following"), ("median_followers", "Median followers"), ("share_with_profile_pic", "Share with profile picture")]):
        for j, lab in enumerate(["real", "fake"]):
            vals = [shift[(shift.dataset == d) & (shift.label == lab)][col].iloc[0] for d in ["InstaFake", "Kaggle"]]
            ax.bar(np.arange(2) + (j - 0.5) * 0.38, vals, 0.38, color=ACCENT if lab == "fake" else QUIET, label=lab)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["InstaFake", "Kaggle"]); ax.set_title(title, loc="left", fontsize=11)
    axes[0].legend(frameon=False, fontsize=10)
    fig.suptitle("Fake accounts look different in the two datasets", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "dataset_shift.png", dpi=200); plt.close(fig)

    # Figure 3: what each dataset's model relies on (SHAP, Random Forest)
    imp = {}
    for name, d in [("InstaFake", src), ("Kaggle", tgt)]:
        m = make_models()["Random Forest"]; m.fit(d[feats], d[LABEL])
        sv = shap.TreeExplainer(m.named_steps["model"]).shap_values(d[feats])
        sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
        imp[name] = pd.Series(np.abs(sv).mean(0), index=[READABLE[f] for f in feats])
    imp = pd.DataFrame(imp)
    imp = (imp / imp.sum()).sort_values("InstaFake")
    imp.round(4).to_csv(RES / "shap_by_dataset.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = np.arange(len(imp))
    ax.barh(y + 0.2, imp["InstaFake"], 0.4, color=INK, label="Trained on InstaFake")
    ax.barh(y - 0.2, imp["Kaggle"], 0.4, color=ACCENT, label="Trained on Kaggle")
    ax.set_yticks(y); ax.set_yticklabels(imp.index, fontsize=10); ax.set_xlabel("Share of total SHAP importance")
    ax.set_title("The two models rely on different signals", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "shap_by_dataset.png", dpi=200); plt.close(fig)

    summary = {
        "datasets": {"instafake": {"rows": len(src), "fake": int(src[LABEL].sum())}, "kaggle": {"rows": len(tgt), "fake": int(tgt[LABEL].sum())}},
        "features": feats, "seeds": SEEDS,
        "results": json.loads(agg.assign(setup=agg.setup.astype(str)).to_json(orient="records")),
        "shap_share": json.loads(imp.round(4).to_json()),
    }
    (RES / "cross_dataset.json").write_text(json.dumps(summary, indent=2))
    print("Saved to", RES)


if __name__ == "__main__":
    main()
