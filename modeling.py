"""
modeling.py
Steam Game Success Prediction - Supervised Classification + Ablation Study
CS439 Final Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)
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

# Feature configs
numerical_features = ["required_age", "achievements", "average_playtime",
                      "median_playtime", "price"]
binary_features = ["has_windows", "has_mac", "has_linux", "is_english",
                   "has_achievements", "has_multiplayer", "has_coop", "is_free"]
portfolio_features = ["is_new_developer", "num_prior_releases",
                      "avg_prior_review_ratio", "prior_success_rate",
                      "avg_prior_price", "developer_genre_count"]
genre_features = [c for c in X_train.columns if c.startswith("genre_")]
tag_features = [c for c in X_train.columns if c.startswith("tag_")]

game_only = numerical_features + binary_features + genre_features + tag_features
game_cluster = game_only + ["cluster"]
game_cluster_dev = game_cluster + portfolio_features

configs = {
    "A - Game Only": game_only,
    "B - Game + Cluster": game_cluster,
    "C - Game + Cluster + Developer": game_cluster_dev,
}

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, random_state=RANDOM_STATE,
                              eval_metric="logloss", verbosity=0),
}

def evaluate(model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    return {
        "Accuracy":  round(accuracy_score(y_te, y_pred), 4),
        "Precision": round(precision_score(y_te, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_te, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_te, y_pred, zero_division=0), 4),
        "ROC-AUC":   round(roc_auc_score(y_te, y_prob), 4),
    }

# Ablation study
results = []
for config_name, features in configs.items():
    for model_name, model in models.items():
        metrics = evaluate(model, X_train[features], X_test[features], y_train, y_test)
        results.append({"Config": config_name, "Model": model_name, **metrics})

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv("outputs/ablation_results.csv", index=False)

# ROC Curves
plt.figure(figsize=(7, 5))
for model_name, model in models.items():
    model.fit(X_train[game_cluster_dev], y_train)
    RocCurveDisplay.from_estimator(model, X_test[game_cluster_dev], y_test,
                                   name=model_name, ax=plt.gca())
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.title("ROC Curves - Config C (Game + Cluster + Developer)")
plt.tight_layout()
plt.savefig("outputs/figures/roc_curves.png", dpi=150)
plt.close()

# Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (model_name, model) in zip(axes, models.items()):
    model.fit(X_train[game_cluster_dev], y_train)
    y_pred = model.predict(X_test[game_cluster_dev])
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Flop", "Success"])
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(model_name)
plt.tight_layout()
plt.savefig("outputs/figures/confusion_matrices.png", dpi=150)
plt.close()

# Ablation Bar Chart
pivot = results_df.pivot(index="Model", columns="Config", values="ROC-AUC")
pivot.plot(kind="bar", figsize=(9, 5), rot=15)
plt.ylabel("ROC-AUC")
plt.title("Ablation Study - ROC-AUC by Model and Feature Configuration")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/figures/ablation_bar.png", dpi=150)
plt.close()