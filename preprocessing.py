"""
preprocessing.py
Steam Game Success Prediction - Data Preprocessing Pipeline
CS439 Final Project
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

TOP_N_TAGS = 20
SUCCESS_OWNERS = 50000
SUCCESS_RATIO = 0.70
TEST_SIZE = 0.20
RANDOM_STATE = 42

steam = pd.read_csv("steam.csv")
tags = pd.read_csv("steamspy_tag_data.csv")

df = pd.merge(steam, tags, on="appid", how="inner")
df.dropna(subset=["developer", "publisher"], inplace=True)

# Take lower bound of owner range string
def parse_owners(s):
    return int(s.strip().split("-")[0].replace(",", ""))

df["owners_lower"] = df["owners"].apply(parse_owners)

df["total_ratings"] = df["positive_ratings"] + df["negative_ratings"]
df = df[df["total_ratings"] > 0].copy()
df["review_ratio"] = df["positive_ratings"] / df["total_ratings"]
df["success"] = (
    (df["owners_lower"] >= SUCCESS_OWNERS) &
    (df["review_ratio"] >= SUCCESS_RATIO)
).astype(int)

df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["release_year"] = df["release_date"].dt.year
df.dropna(subset=["release_date"], inplace=True)

# Binary mapping
df["has_windows"] = df["platforms"].str.contains("windows").astype(int)
df["has_mac"] = df["platforms"].str.contains("mac").astype(int)
df["has_linux"] = df["platforms"].str.contains("linux").astype(int)
df["is_english"] = df["english"].astype(int)
df["has_achievements"] = (df["achievements"] > 0).astype(int)
df["has_multiplayer"] = df["categories"].str.contains("Multi-player", case=False, na=False).astype(int)
df["has_coop"] = df["categories"].str.contains("Co-op", case=False, na=False).astype(int)
df["is_free"] = (df["price"] == 0).astype(int)

# One-hot encode genres, keep those appearing in >= 1% of games
genres_split = df["genres"].str.get_dummies(sep=";")
genres_split.columns = ["genre_" + c.strip().lower().replace(" ", "_") for c in genres_split.columns]
min_count = int(0.01 * len(df))
genres_split = genres_split.loc[:, genres_split.sum() >= min_count]
df = pd.concat([df.reset_index(drop=True), genres_split.reset_index(drop=True)], axis=1)

# Top N tags by total score
tag_cols = [c for c in df.columns if c in tags.columns and c != "appid"]
top_tags = df[tag_cols].sum().sort_values(ascending=False).head(TOP_N_TAGS).index.tolist()
tag_rename = {t: "tag_" + t for t in top_tags}
df.rename(columns=tag_rename, inplace=True)
top_tag_cols = list(tag_rename.values())

# Developer portfolio features using only prior releases to prevent leakage
df_sorted = df.sort_values(["developer", "release_date"]).reset_index(drop=True)
portfolio_records = []

for _, row in df_sorted.iterrows():
    prior = df_sorted[
        (df_sorted["developer"] == row["developer"]) &
        (df_sorted["release_date"] < row["release_date"])
    ]
    if len(prior) == 0:
        portfolio_records.append({
            "appid": row["appid"], "is_new_developer": 1,
            "num_prior_releases": 0, "avg_prior_review_ratio": 0.0,
            "prior_success_rate": 0.0, "avg_prior_price": 0.0,
            "developer_genre_count": 0,
        })
    else:
        portfolio_records.append({
            "appid": row["appid"], "is_new_developer": 0,
            "num_prior_releases": len(prior),
            "avg_prior_review_ratio": prior["review_ratio"].mean(),
            "prior_success_rate": prior["success"].mean(),
            "avg_prior_price": prior["price"].mean(),
            "developer_genre_count": prior["genres"].str.split(";").explode().nunique(),
        })

df = pd.merge(df, pd.DataFrame(portfolio_records), on="appid", how="left")

numerical_features = ["required_age", "achievements", "average_playtime",
                      "median_playtime", "price"]
binary_features = ["has_windows", "has_mac", "has_linux", "is_english",
                   "has_achievements", "has_multiplayer", "has_coop", "is_free"]
portfolio_features = ["is_new_developer", "num_prior_releases",
                      "avg_prior_review_ratio", "prior_success_rate",
                      "avg_prior_price", "developer_genre_count"]
genre_features = list(genres_split.columns)
tag_features = top_tag_cols
all_features = numerical_features + binary_features + portfolio_features + genre_features + tag_features

df_model = df[["appid", "name", "developer", "release_date", "success"] + all_features].dropna()

X = df_model[all_features]
y = df_model["success"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

# Fit scaler on train to prevent leakage
scale_cols = numerical_features + portfolio_features
scaler = StandardScaler()
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test[scale_cols] = scaler.transform(X_test[scale_cols])

os.makedirs("outputs", exist_ok=True)
X_train.to_csv("outputs/X_train.csv", index=False)
X_test.to_csv("outputs/X_test.csv", index=False)
y_train.to_csv("outputs/y_train.csv", index=False)
y_test.to_csv("outputs/y_test.csv", index=False)
df_model.to_csv("outputs/steam_clean.csv", index=False)