"""Scoring models and the generalization experiment (objectives O3 and O4)."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .models import SEED, make_models
from .data import LABEL


def split(df, features, test_size=0.2):
    X, y = df[features], df[LABEL]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def scores(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def compare_models(df, features, use_smote=True, cv_folds=5):
    """Train all five models; report test-set scores and cross-validated F1."""
    X_tr, X_te, y_tr, y_te = split(df, features)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, model in make_models(use_smote).items():
        cv_f1 = cross_val_score(clone(model), X_tr, y_tr, cv=cv, scoring="f1")
        model.fit(X_tr, y_tr)
        fitted[name] = model
        rows.append({"model": name, **scores(model, X_te, y_te),
                     "cv_f1_mean": cv_f1.mean(), "cv_f1_std": cv_f1.std()})
    return pd.DataFrame(rows), fitted, (X_tr, X_te, y_tr, y_te)


def generalization_experiment(global_df, indian_df, features, model_name="XGBoost"):
    """Setups A, B and C from the proposal, all tested on the same Indian accounts.

    A: train on global data only
    B: train on Indian data only
    C: train on global + Indian data
    """
    ind_tr, ind_te = train_test_split(indian_df, test_size=0.3, stratify=indian_df[LABEL],
                                      random_state=SEED)
    setups = {
        "A: global only": global_df,
        "B: Indian only": ind_tr,
        "C: global + Indian": pd.concat([global_df, ind_tr], ignore_index=True),
    }
    rows = []
    for name, train in setups.items():
        model = make_models()[model_name]
        model.fit(train[features], train[LABEL])
        rows.append({"setup": name, "train_rows": len(train),
                     **scores(model, ind_te[features], ind_te[LABEL])})
    return pd.DataFrame(rows)


def best_threshold(y, proba):
    """Threshold that maximises F1 on labelled data."""
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def cross_dataset_experiment(source, target, features, model_name, seed, target_test_size=0.3):
    """One run of the cross-dataset study (the A/B/C design, with a second public dataset).

    in-domain : train and test on the source dataset (80/20)
    A         : train on all of the source, test on the target test split
    A + threshold : model A, with its decision threshold re-tuned on the labelled target training split
    B         : train on the target training split only
    C         : train on the source + target training split
    reverse   : train on the target, test on the source test split
    """
    from .data import LABEL
    s_tr, s_te = train_test_split(source, test_size=0.2, stratify=source[LABEL], random_state=seed)
    t_tr, t_te = train_test_split(target, test_size=target_test_size, stratify=target[LABEL], random_state=seed)
    rows = []

    def run(name, train, test, threshold=0.5, model=None):
        if model is None:
            model = make_models()[model_name]
            model.fit(train[features], train[LABEL])
        proba = model.predict_proba(test[features])[:, 1]
        pred = (proba >= threshold).astype(int)
        y = test[LABEL]
        rows.append({"setup": name, "model": model_name, "seed": seed, "train_rows": len(train),
                     "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
                     "roc_auc": roc_auc_score(y, proba), "threshold": threshold})
        return model

    run("in-domain", s_tr, s_te)
    m_a = run("A: source only", source, t_te)
    t = best_threshold(t_tr[LABEL], m_a.predict_proba(t_tr[features])[:, 1])
    run("A + threshold", source, t_te, threshold=t, model=m_a)
    run("B: target only", t_tr, t_te)
    run("C: source + target", pd.concat([source, t_tr], ignore_index=True), t_te)
    run("reverse: target to source", target, s_te)
    return rows
