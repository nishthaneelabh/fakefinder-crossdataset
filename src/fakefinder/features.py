"""Turning raw profile numbers into model features."""
import numpy as np
import pandas as pd

from .data import COMMON_COLUMNS, INDIAN_EXTRA_COLUMNS


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios and log counts that make patterns easier to learn.

    A fake follower typically follows thousands of accounts but has few
    followers and posts, so ratios carry more signal than raw counts.
    """
    out = df.copy()
    out["follower_following_ratio"] = out["followers"] / (out["following"] + 1)
    out["posts_per_follower"] = out["posts"] / (out["followers"] + 1)
    if "username_digits" in out and "username_length" in out:
        out["username_digit_share"] = out["username_digits"] / out["username_length"].clip(lower=1)
    for col in ["posts", "followers", "following"]:
        out[f"log_{col}"] = np.log1p(out[col])
    return out


DERIVED_COLUMNS = [
    "follower_following_ratio", "posts_per_follower", "username_digit_share",
    "log_posts", "log_followers", "log_following",
]

# Features both public datasets share (InstaFake and Kaggle), used for the cross-dataset study.
CROSS_COLUMNS = [
    "posts", "followers", "following", "has_profile_pic", "is_private", "bio_length",
    "username_digit_share", "follower_following_ratio", "posts_per_follower",
    "log_posts", "log_followers", "log_following",
]

# Feature sets used in the experiments.
FEATURE_SETS = {
    "raw": COMMON_COLUMNS,
    "raw+derived": COMMON_COLUMNS + DERIVED_COLUMNS,
    # Only possible on the Indian dataset (objective O2).
    "raw+derived+indian": COMMON_COLUMNS + DERIVED_COLUMNS + INDIAN_EXTRA_COLUMNS,
    "cross": CROSS_COLUMNS,
}

READABLE = {
    "posts": "Number of posts", "followers": "Followers", "following": "Following",
    "has_profile_pic": "Has profile picture", "is_private": "Private account",
    "bio_length": "Bio length", "username_length": "Username length",
    "username_digits": "Digits in username",
    "follower_following_ratio": "Followers / following", "posts_per_follower": "Posts / followers",
    "username_digit_share": "Share of digits in username",
    "log_posts": "Posts (log)", "log_followers": "Followers (log)", "log_following": "Following (log)",
    "has_external_link": "Has external link", "bio_indian_script": "Bio in an Indian script",
    "name_matches_username": "Name matches username", "fullname_words": "Words in full name",
}
