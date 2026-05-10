"""
clustering.py
Steam Game Success Prediction - K-Means Market Segmentation
CS439 Final Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import os

RANDOM_STATE = 42
K_RANGE = range(2, 11)
os.makedirs("outputs/figures", exist_ok=True)

df = pd.read_csv("outputs/steam_clean.csv")
tag_cols = [c for c in df.columns if c.startswith("tag_")]
X_cluster = np.log1p(df[tag_cols].copy())
X_scaled = StandardScaler().fit_transform(X_cluster)

# Elbow
inertias = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(list(K_RANGE), inertias, marker="o", color="steelblue")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (SSE)")
plt.title("Elbow Method")
plt.xticks(list(K_RANGE))
plt.tight_layout()
plt.savefig("outputs/figures/elbow.png", dpi=150)
plt.close()

# Silhouette Analysis
silhouette_scores = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels, sample_size=5000, random_state=RANDOM_STATE)
    silhouette_scores.append(score)

plt.figure(figsize=(7, 4))
plt.plot(list(K_RANGE), silhouette_scores, marker="o", color="darkorange")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score by k")
plt.xticks(list(K_RANGE))
plt.tight_layout()
plt.savefig("outputs/figures/silhouette.png", dpi=150)
plt.close()

# Fit Final Model
best_k = int(input("Enter chosen k based on the plots: "))
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

km_final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
df["cluster"] = km_final.fit_predict(X_scaled)

# Cluster Summary
print("\nCluster distribution:")
print(df["cluster"].value_counts().sort_index())

print("\nSuccess rate per cluster:")
print(df.groupby("cluster")["success"].mean().round(3))

print("\nTop tags per cluster:")
cluster_centers = pd.DataFrame(
    scaler.inverse_transform(km_final.cluster_centers_),
    columns=tag_cols
)
for i in range(best_k):
    top = cluster_centers.iloc[i].sort_values(ascending=False).head(5)
    top_names = [t.replace("tag_", "") for t in top.index]
    print(f"  Cluster {i}: {top_names}")

# PCA Visualization
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
explained = pca.explained_variance_ratio_

plt.figure(figsize=(9, 6))
for i in range(best_k):
    mask = df["cluster"] == i
    plt.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        s=8, alpha=0.4, color=plt.cm.tab10.colors[i], label=f"Cluster {i}"
    )
plt.xlabel(f"PC1 ({explained[0]:.1%} variance)")
plt.ylabel(f"PC2 ({explained[1]:.1%} variance)")
plt.title("Game Market Segments - PCA Projection")
plt.legend(markerscale=3)
plt.tight_layout()
plt.savefig("outputs/figures/pca_clusters.png", dpi=150)
plt.close()

df.to_csv("outputs/steam_clustered.csv", index=False)