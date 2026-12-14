"""FakeFinder web app (early version for Review 2).

Run from the project folder:
    python scripts/run_experiments.py   # trains and saves models/best_model.joblib
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from fakefinder.features import READABLE, add_derived_features

st.set_page_config(page_title="FakeFinder", page_icon=None, layout="centered")
st.title("FakeFinder")
st.caption("Is this Instagram account real or fake? Enter the numbers from its public profile.")

bundle_path = ROOT / "models" / "best_model.joblib"
if not bundle_path.exists():
    st.error("No trained model yet. Run `python scripts/run_experiments.py` first.")
    st.stop()
bundle = joblib.load(bundle_path)
pipe, features = bundle["model"], bundle["features"]

c1, c2, c3 = st.columns(3)
posts = c1.number_input("Posts", 0, 10_000_000, 12)
followers = c2.number_input("Followers", 0, 1_000_000_000, 150)
following = c3.number_input("Following", 0, 10_000_000, 300)
username = st.text_input("Username (used only to count length and digits, never stored)", "rahul_kumar_98")
bio_length = st.number_input("Bio length (characters)", 0, 500, 20)
c4, c5 = st.columns(2)
has_pic = c4.checkbox("Has a profile picture", True)
private = c5.checkbox("Private account", False)

row = pd.DataFrame([{
    "posts": posts, "followers": followers, "following": following,
    "has_profile_pic": int(has_pic), "is_private": int(private), "bio_length": bio_length,
    "username_length": len(username), "username_digits": sum(ch.isdigit() for ch in username),
}])
X = add_derived_features(row)[features]

if st.button("Check account", type="primary"):
    p_fake = float(pipe.predict_proba(X)[0, 1])
    verdict = "Likely FAKE" if p_fake >= 0.5 else "Likely REAL"
    st.subheader(f"{verdict}  ({p_fake:.0%} chance of being fake)")

    model = pipe.named_steps["model"]
    try:
        sv = shap.TreeExplainer(model).shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv
        contrib = pd.Series(sv[0], index=features)
        # Merge "posts" and "log_posts" etc. into one reason, shown with the raw value.
        contrib = contrib.groupby(lambda f: f[4:] if f.startswith("log_") else f).sum()
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(3)
        st.markdown("**Top reasons**")
        for feat, val in top.items():
            direction = "towards fake" if val > 0 else "towards real"
            v = X.iloc[0][feat]
            shown = f"{v:.2f}" if feat in ("follower_following_ratio", "posts_per_follower", "username_digit_share") else f"{v:,.0f}"
            st.write(f"- {READABLE.get(feat, feat)} = {shown}  ->  pushes {direction}")
    except Exception:
        st.info("Explanations are available for tree models (Random Forest, XGBoost, Decision Tree).")

st.divider()
st.caption(f"Model: {bundle['name']}, trained on the public InstaFake dataset. "
           "This is a probability, not a final judgement; a person should check flagged accounts.")
