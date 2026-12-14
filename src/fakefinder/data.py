"""Loading the public InstaFake dataset and the team's Indian dataset.

Every dataset is turned into the same column names (see COMMON_COLUMNS),
so the same feature and model code works on all of them.
"""
from pathlib import Path
import json
import subprocess

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INSTAFAKE_DIR = RAW_DIR / "instafake-dataset"
INDIAN_CSV = ROOT / "data" / "indian" / "indian_accounts.csv"

INSTAFAKE_URL = "https://github.com/fcakyon/instafake-dataset.git"
# Public mirror of the Kaggle "Instagram fake spammer genuine accounts" dataset (free4ever1).
KAGGLE_DIR = RAW_DIR / "IGAudit"
KAGGLE_URL = "https://github.com/athiyadeviyani/IGAudit.git"

# Columns every dataset must have after loading.
COMMON_COLUMNS = [
    "posts", "followers", "following",
    "has_profile_pic", "is_private",
    "bio_length", "username_length", "username_digits",
]
# Extra columns only our Indian dataset has (InstaFake does not record them).
INDIAN_EXTRA_COLUMNS = ["has_external_link", "bio_indian_script"]
LABEL = "is_fake"

INSTAFAKE_RENAME = {
    "userMediaCount": "posts",
    "userFollowerCount": "followers",
    "userFollowingCount": "following",
    "userHasProfilPic": "has_profile_pic",
    "userIsPrivate": "is_private",
    "userBiographyLength": "bio_length",
    "usernameLength": "username_length",
    "usernameDigitCount": "username_digits",
    "isFake": LABEL,
}


def download_instafake():
    """Clone the InstaFake dataset from GitHub (only the first time)."""
    if INSTAFAKE_DIR.exists():
        return INSTAFAKE_DIR
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", INSTAFAKE_URL, str(INSTAFAKE_DIR)], check=True)
    return INSTAFAKE_DIR


def load_instafake(path=None) -> pd.DataFrame:
    """Load the fake/real part of InstaFake (Akyon & Kalfaoglu, 2019)."""
    base = Path(path) if path else download_instafake()
    folder = base / "data" / "fake-v1.0"
    frames = []
    for name in ["fakeAccountData.json", "realAccountData.json"]:
        with open(folder / name, encoding="utf-8") as f:
            frames.append(pd.DataFrame(json.load(f)))
    df = pd.concat(frames, ignore_index=True).rename(columns=INSTAFAKE_RENAME)
    df = df[COMMON_COLUMNS + [LABEL]].astype(float)
    df[LABEL] = df[LABEL].astype(int)
    df["source"] = "instafake"
    return df


def download_kaggle():
    """Clone the GitHub mirror of the Kaggle dataset (only the first time)."""
    if KAGGLE_DIR.exists():
        return KAGGLE_DIR
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", KAGGLE_URL, str(KAGGLE_DIR)], check=True)
    return KAGGLE_DIR


def load_kaggle(path=None) -> pd.DataFrame:
    """Load the Kaggle Instagram fake/genuine dataset (696 accounts, half fake).

    It records the share of digits in the username but not the username length,
    so cross-dataset work uses the features both datasets share (CROSS_COLUMNS).
    """
    base = Path(path) if path else download_kaggle()
    df = pd.concat([pd.read_csv(base / "train.csv"), pd.read_csv(base / "test.csv")], ignore_index=True)
    out = pd.DataFrame({
        "posts": df["#posts"], "followers": df["#followers"], "following": df["#follows"],
        "has_profile_pic": df["profile pic"], "is_private": df["private"],
        "bio_length": df["description length"], "username_digit_share": df["nums/length username"],
        "has_external_link": df["external URL"], LABEL: df["fake"],
    }).astype(float)
    out[LABEL] = out[LABEL].astype(int)
    out["source"] = "kaggle"
    return out


def load_indian(path=INDIAN_CSV, min_rows=50) -> pd.DataFrame | None:
    """Load the team's hand-labelled Indian accounts.

    Keeps only rows where both labellers agree on 'real' or 'fake'.
    Returns None if the file is missing or has fewer than `min_rows` usable rows.
    """
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    a = df["label_member_a"].str.strip().str.lower()
    b = df["label_member_b"].str.strip().str.lower()
    keep = (a == b) & a.isin(["real", "fake"])
    df = df[keep].copy()
    if len(df) < min_rows:
        return None
    df[LABEL] = (a[keep] == "fake").astype(int)
    for col in COMMON_COLUMNS + INDIAN_EXTRA_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0) if col in df else 0
    df["source"] = "indian"
    return df[COMMON_COLUMNS + INDIAN_EXTRA_COLUMNS + [LABEL, "source"]]


def labeller_agreement(path=INDIAN_CSV):
    """Cohen's kappa between the two labellers (objective O1)."""
    from sklearn.metrics import cohen_kappa_score
    df = pd.read_csv(path)
    a = df["label_member_a"].str.strip().str.lower()
    b = df["label_member_b"].str.strip().str.lower()
    both = a.notna() & b.notna() & (a != "") & (b != "")
    return cohen_kappa_score(a[both], b[both]), int(both.sum())
