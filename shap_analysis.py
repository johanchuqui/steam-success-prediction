"""
shap_analysis.py
Steam Game Success Prediction - SHAP Interpretability Analysis
CS439 Final Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
import warnings
import os

warnings.filterwarnings("ignore")
os.makedirs("outputs/figures", exist_ok=True)
RANDOM_STATE = 42

X_train = pd.read_csv("outputs/X_train.csv")
X_test = pd.read_csv("outputs/X_test.csv")
y_train = pd.read_csv("outputs/y_train.csv").squeeze()
y_test = pd.read_csv("outputs/y_test.csv").squeeze()

clustered = pd.read_csv("outputs/steam_clustered.csv")[["appid", "cluster"]]
steam_clean = pd.read_csv("outputs/steam_clean.csv")[["appid"]]

X_train = X_train.copy()
X_test = X_test.copy()
X_train["cluster"] = steam_clean.iloc[X_train.index].merge(clustered, on="appid", how="left")["cluster"].values
X_test["cluster"] = steam_clean.iloc[X_test.index].merge(clustered, on="appid", how="left")["cluster"].values

# Config C feature set
numerical_features = ["required_age", "achievements", "average_playtime",
                      "median_playtime", "price"]
binary_features = ["has_windows", "has_mac", "has_linux", "is_english",
                   "has_achievements", "has_multiplayer", "has_coop", "is_free"]
portfolio_features = ["is_new_developer", "num_prior_releases",
                      "avg_prior_review_ratio", "prior_success_rate",
                      "avg_prior_price", "developer_genre_count"]
genre_features = [c for c in X_train.columns if c.startswith("genre_")]
tag_features = [c for c in X_train.columns if c.startswith("tag_")]
all_features = numerical_features + binary_features + portfolio_features + genre_features + tag_features + ["cluster"]

X_tr = X_train[all_features]
X_te = X_test[all_features]

# Fit model and compute SHAP values
model = XGBClassifier(n_estimators=200, random_state=RANDOM_STATE,
                      eval_metric="logloss", verbosity=0)
model.fit(X_tr, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_te)

# Global beeswarm plot
plt.figure()
shap.summary_plot(shap_values, X_te, max_display=20, show=False)
plt.title("SHAP Feature Importance - XGBoost (Config C)")
plt.tight_layout()
plt.savefig("outputs/figures/shap_global.png", dpi=150, bbox_inches="tight")
plt.close()

# Global bar plot
plt.figure()
shap.summary_plot(shap_values, X_te, plot_type="bar", max_display=20, show=False)
plt.title("Mean Absolute SHAP Values - Top 20 Features")
plt.tight_layout()
plt.savefig("outputs/figures/shap_bar.png", dpi=150, bbox_inches="tight")
plt.close()

# Per-cluster SHAP bar plots
cluster_ids = sorted(X_te["cluster"].dropna().unique())
shap_df = pd.DataFrame(shap_values, columns=all_features)
shap_df["cluster"] = X_te["cluster"].values

cluster_labels = {0: "Multiplayer\nAction", 1: "Casual\nIndie",
                  2: "Story-Driven\nIndie", 3: "Mainstream\nIndie"}

fig, axes = plt.subplots(1, len(cluster_ids), figsize=(5 * len(cluster_ids), 6), sharey=True)
for ax, cid in zip(axes, cluster_ids):
    cluster_shap = shap_df[shap_df["cluster"] == cid].drop(columns="cluster")
    mean_abs = cluster_shap.abs().mean().sort_values(ascending=False).head(10).iloc[::-1]
    clean_names = [n.replace("tag_", "").replace("genre_", "").replace("_", " ") for n in mean_abs.index]
    ax.barh(clean_names, mean_abs.values, color="steelblue")
    ax.set_title(f"Cluster {int(cid)}: {cluster_labels.get(int(cid), '')}")
    ax.set_xlabel("Mean |SHAP|")

plt.suptitle("Top 10 SHAP Features per Market Segment", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig("outputs/figures/shap_per_cluster.png", dpi=150, bbox_inches="tight")
plt.close()