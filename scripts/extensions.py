"""Extensions to the cross-dataset study.

1. Label budget: how many labelled accounts from the new dataset are needed to
   recover the score? (10, 25, 50, 100, 200 and all of the target training split)
2. Label-free fixes: can we close the gap without labelling anything?
   - per-dataset standardisation (each dataset scaled by its own mean and std)
   - per-dataset percentile ranks (each value replaced by its rank within its own dataset)
   - prior-shift correction (Saerens et al., 2002, EM estimate of the new share of fakes)
3. Statistics: mean, standard deviation and 95% confidence intervals over the
   random splits, and paired t-tests (Holm-corrected) for the main comparisons.

Usage (from the project folder, after scripts/cross_dataset.py):
    python scripts/extensions.py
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
from scipy import stats
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from fakefinder.data import LABEL, load_instafake, load_kaggle
from fakefinder.evaluate import best_threshold
from fakefinder.features import FEATURE_SETS, add_derived_features
from fakefinder.models import make_models

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, ACCENT, QUIET, MID, TEAL = "#1C1C1E", "#D6453D", "#B9B6BF", "#6B6B76", "#0FA3A3"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

FEATS = FEATURE_SETS["cross"]
MODELS = ["Random Forest", "Logistic Regression"]
SEEDS_MAIN = [0, 1, 2, 3, 4]          # same splits as scripts/cross_dataset.py
SEEDS_BUDGET = list(range(10))         # more repeats: small labelled samples vary a lot
BUDGETS = [10, 25, 50, 100, 200]


def score(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {"f1": f1_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "roc_auc": roc_auc_score(y, proba)}


def fit(model_name, train, use_smote=True):
    n_min = int(min(train[LABEL].sum(), len(train) - train[LABEL].sum()))
    m = make_models(use_smote=use_smote and n_min >= 6)[model_name]   # SMOTE needs 6+ of each class
    m.fit(train[FEATS], train[LABEL])
    return m


def labelled_sample(t_tr, k, seed):
    if k >= len(t_tr):
        return t_tr
    s, _ = train_test_split(t_tr, train_size=k, stratify=t_tr[LABEL], random_state=1000 + seed)
    if s[LABEL].nunique() < 2:  # guarantee at least one of each class
        s = pd.concat([s.iloc[:-1], t_tr[t_tr[LABEL] != s[LABEL].iloc[0]].sample(1, random_state=seed)])
    return s


# ---------------------------------------------------------------- 1. label budget
def label_budget(src, tgt, direction):
    rows = []
    for model_name in MODELS:
        for seed in SEEDS_BUDGET:
            t_tr, t_te = train_test_split(tgt, test_size=0.3, stratify=tgt[LABEL], random_state=seed)
            m_a = fit(model_name, src)
            p_a_te = m_a.predict_proba(t_te[FEATS])[:, 1]
            base = {"direction": direction, "model": model_name, "seed": seed}
            rows.append({**base, "labels": 0, "method": "No new labels (A)", **score(t_te[LABEL], p_a_te)})
            for k in BUDGETS + [len(t_tr)]:
                lab = labelled_sample(t_tr, k, seed)
                kk = len(lab)
                t = best_threshold(lab[LABEL], m_a.predict_proba(lab[FEATS])[:, 1])
                rows.append({**base, "labels": kk, "method": "Re-tune threshold", **score(t_te[LABEL], p_a_te, t)})
                m_c = fit(model_name, pd.concat([src, lab], ignore_index=True))
                rows.append({**base, "labels": kk, "method": "Add to training", **score(t_te[LABEL], m_c.predict_proba(t_te[FEATS])[:, 1])})
                m_b = fit(model_name, lab)
                rows.append({**base, "labels": kk, "method": "New data only", **score(t_te[LABEL], m_b.predict_proba(t_te[FEATS])[:, 1])})
    return rows


# ---------------------------------------------------------------- 2. label-free fixes
def zscore(train_df, apply_df):
    mu, sd = train_df[FEATS].mean(), train_df[FEATS].std().replace(0, 1)
    out = apply_df.copy(); out[FEATS] = (apply_df[FEATS] - mu) / sd
    return out


def rank(train_df, apply_df):
    out = apply_df.copy()
    for c in FEATS:
        ref = np.sort(train_df[c].values)
        lo = np.searchsorted(ref, apply_df[c].values, side="left")
        hi = np.searchsorted(ref, apply_df[c].values, side="right")
        out[c] = (lo + hi) / (2 * len(ref))       # mid-rank percentile, ties handled
    return out


def em_prior(proba, train_prior, iters=200, tol=1e-6):
    """Saerens, Latinne & Decaestecker (2002): adjust posteriors to an unknown new class prior."""
    pi = train_prior
    for _ in range(iters):
        w1, w0 = pi / train_prior, (1 - pi) / (1 - train_prior)
        adj = w1 * proba / (w1 * proba + w0 * (1 - proba))
        new = adj.mean()
        if abs(new - pi) < tol:
            break
        pi = new
    return adj, pi


def label_free(src, tgt, direction):
    rows = []
    for model_name in MODELS:
        for seed in SEEDS_MAIN:
            t_tr, t_te = train_test_split(tgt, test_size=0.3, stratify=tgt[LABEL], random_state=seed)
            t_unlab = t_tr.drop(columns=[LABEL])   # target training split WITHOUT labels
            base = {"direction": direction, "model": model_name, "seed": seed}
            m = fit(model_name, src)
            p = m.predict_proba(t_te[FEATS])[:, 1]
            rows.append({**base, "method": "No fix (A)", **score(t_te[LABEL], p)})
            # each dataset scaled with its own statistics (target statistics from unlabelled accounts)
            m_z = fit(model_name, zscore(src, src))
            rows.append({**base, "method": "Per-dataset scaling", **score(t_te[LABEL], m_z.predict_proba(zscore(t_unlab, t_te)[FEATS])[:, 1])})
            m_r = fit(model_name, rank(src, src))
            rows.append({**base, "method": "Per-dataset ranks", **score(t_te[LABEL], m_r.predict_proba(rank(t_unlab, t_te)[FEATS])[:, 1])})
            # SMOTE balances training, so the model's own prior is 0.5
            p_unlab = m.predict_proba(t_unlab[FEATS])[:, 1]
            _, pi_hat = em_prior(p_unlab, 0.5)
            w1, w0 = pi_hat / 0.5, (1 - pi_hat) / 0.5
            p_adj = w1 * p / (w1 * p + w0 * (1 - p))
            rows.append({**base, "method": "Prior-shift correction", "estimated_fake_share": pi_hat,
                         "true_fake_share": float(tgt[LABEL].mean()), **score(t_te[LABEL], p_adj)})
    return rows


# ---------------------------------------------------------------- 3. statistics
def ci95(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * pvals[j]); adj[j] = min(run, 1.0)
    return adj


def statistics():
    raw = pd.read_csv(RES / "cross_dataset_runs.csv")
    summ = []
    for (m, s), g in raw.groupby(["model", "setup"]):
        lo, hi = ci95(g.f1)
        summ.append({"model": m, "setup": s, "n_splits": len(g), "f1_mean": g.f1.mean(), "f1_std": g.f1.std(ddof=1),
                     "f1_ci95_low": lo, "f1_ci95_high": hi, "recall_mean": g.recall.mean(), "precision_mean": g.precision.mean()})
    summ = pd.DataFrame(summ).round(4)
    pairs = [("in-domain", "A: source only", "Score drops on the new dataset"),
             ("A: source only", "A + threshold", "Re-tuning the threshold helps"),
             ("A: source only", "C: source + target", "Adding new data to training helps"),
             ("C: source + target", "B: target only", "Target-only vs combined")]
    tests = []
    for m, g in raw.groupby("model"):
        piv = g.pivot(index="seed", columns="setup", values="f1")
        for a, b, what in pairs:
            d = piv[b] - piv[a]
            t, p = stats.ttest_rel(piv[b], piv[a])
            tests.append({"model": m, "comparison": f"{b} vs {a}", "meaning": what, "mean_difference": d.mean(),
                          "diff_ci95_low": ci95(d)[0], "diff_ci95_high": ci95(d)[1], "t": t, "p": p})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = np.concatenate([holm(g.p.values) for _, g in tests.groupby("model", sort=False)])
    return summ, tests.round(5)


def main():
    src = add_derived_features(load_instafake())
    tgt = add_derived_features(load_kaggle())

    print("1/3 label budget ...")
    bud = pd.DataFrame(label_budget(src, tgt, "InstaFake to Kaggle") + label_budget(tgt, src, "Kaggle to InstaFake"))
    bud.to_csv(RES / "label_budget_runs.csv", index=False)
    bud_agg = (bud.groupby(["direction", "model", "method", "labels"])[["f1", "recall", "precision", "roc_auc"]]
               .agg(["mean", "std"]).round(4))
    bud_agg.columns = [f"{a}_{b}" for a, b in bud_agg.columns]
    bud_agg = bud_agg.reset_index()
    bud_agg.to_csv(RES / "label_budget.csv", index=False)

    print("2/3 label-free fixes ...")
    lf = pd.DataFrame(label_free(src, tgt, "InstaFake to Kaggle") + label_free(tgt, src, "Kaggle to InstaFake"))
    lf.to_csv(RES / "label_free_runs.csv", index=False)
    cols = ["f1", "recall", "precision", "roc_auc", "estimated_fake_share"]
    lf_agg = lf.groupby(["direction", "model", "method"], sort=False)[cols].agg(["mean", "std"]).round(4)
    lf_agg.columns = [f"{a}_{b}" for a, b in lf_agg.columns]
    lf_agg = lf_agg.reset_index().dropna(axis=1, how="all")
    lf_agg.to_csv(RES / "label_free.csv", index=False)
    print(lf_agg[["direction", "model", "method", "f1_mean", "f1_std", "recall_mean"]].to_string(index=False))

    print("3/3 statistics ...")
    summ, tests = statistics()
    summ.to_csv(RES / "cross_dataset_ci.csv", index=False)
    tests.to_csv(RES / "significance_tests.csv", index=False)
    print(tests[tests.model == "Random Forest"].to_string(index=False))

    # Figure: label budget (Random Forest, both directions)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    styles = {"Re-tune threshold": (TEAL, "o"), "Add to training": (INK, "s"), "New data only": (QUIET, "^")}
    for ax, direction in zip(axes, ["InstaFake to Kaggle", "Kaggle to InstaFake"]):
        sub = bud_agg[(bud_agg.direction == direction) & (bud_agg.model == "Random Forest")]
        a0 = sub[sub.method == "No new labels (A)"].f1_mean.iloc[0]
        ax.axhline(a0, color=ACCENT, lw=1.2, ls="--"); ax.annotate(f"no new labels: {a0:.2f}", (0.99, a0 - 0.012), xycoords=("axes fraction", "data"), ha="right", va="top", color=ACCENT, fontsize=9)
        for meth, (c, mk) in styles.items():
            s = sub[sub.method == meth].sort_values("labels")
            ax.errorbar(s.labels, s.f1_mean, yerr=s.f1_std, color=c, marker=mk, ms=4, lw=1.4, capsize=2, label=meth)
        ax.set_xscale("log"); ax.set_xticks(sorted(sub.labels.unique()[sub.labels.unique() > 0]))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.minorticks_off()
        ax.set_xlabel("Labelled accounts from the new dataset"); ax.set_title(direction, loc="left", fontsize=11)
        ax.grid(axis="y", color="#E6E3DF", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("F1 on the new dataset"); axes[0].set_ylim(0.3, 1.0)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("How many labelled accounts are needed? (Random Forest, 10 splits)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "label_budget.png", dpi=200); plt.close(fig)

    # Figure: label-free fixes (Random Forest, both directions)
    meths = ["No fix (A)", "Per-dataset scaling", "Per-dataset ranks", "Prior-shift correction"]
    fig, ax = plt.subplots(figsize=(8, 3.6)); w = 0.38; x = np.arange(len(meths))
    for i, (direction, c) in enumerate([("InstaFake to Kaggle", ACCENT), ("Kaggle to InstaFake", INK)]):
        s = lf_agg[(lf_agg.direction == direction) & (lf_agg.model == "Random Forest")].set_index("method").loc[meths]
        bars = ax.bar(x + (i - 0.5) * w, s.f1_mean, w, yerr=s.f1_std, color=c, label=direction, capsize=2, error_kw={"lw": 0.8})
        for b, v, e in zip(bars, s.f1_mean, s.f1_std):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=MID)
    ax.set_xticks(x); ax.set_xticklabels(["No fix", "Per-dataset\nscaling", "Per-dataset\nranks", "Prior-shift\ncorrection"])
    ax.set_ylabel("F1 on the new dataset"); ax.set_ylim(0, 1.08); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_title("Fixes that need no labels (Random Forest, 5 splits)", loc="left", fontsize=12)
    ax.grid(axis="y", color="#E6E3DF", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "label_free.png", dpi=200); plt.close(fig)

    def pick(direction, model, method, labels=None):
        s = bud_agg if labels is not None else lf_agg
        s = s[(s.direction == direction) & (s.model == model) & (s.method == method)]
        if labels is not None:
            s = s[s.labels == labels]
        return s.iloc[0].to_dict()

    summary = {
        "label_budget": json.loads(bud_agg.to_json(orient="records")),
        "label_free": json.loads(lf_agg.to_json(orient="records")),
        "ci": json.loads(summ.to_json(orient="records")),
        "tests": json.loads(tests.to_json(orient="records")),
    }
    (RES / "extensions.json").write_text(json.dumps(summary, indent=2))
    print("Saved to", RES)


if __name__ == "__main__":
    main()
