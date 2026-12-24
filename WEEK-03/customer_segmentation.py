# ==========================
# Customer Segmentation using K-Means
# ==========================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --------------------------
# Load Dataset
# --------------------------
df = pd.read_csv("Mall_Customers.csv")

print("="*50)
print("DATASET SHAPE")
print("="*50)
print(df.shape)

print("\n")

print("="*50)
print("FIRST 5 ROWS")
print("="*50)
print(df.head())

print("\n")

print("="*50)
print("DATASET INFORMATION")
print("="*50)
print(df.info())

print("\n")

print("="*50)
print("MISSING VALUES")
print("="*50)
print(df.isnull().sum())

print("\n")

# --------------------------
# Select Features
# --------------------------

X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

print("="*50)
print("SELECTED FEATURES (First 5 Rows)")
print("="*50)
print(X[:5])

print("\n")

# --------------------------
# Feature Scaling
# --------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("="*50)
print("FEATURE SCALING")
print("="*50)

print("Scaled Mean:")
print(X_scaled.mean(axis=0))

print("\nScaled Standard Deviation:")
print(X_scaled.std(axis=0))

print("\n")

# --------------------------
# Train K-Means
# --------------------------

kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("="*50)
print("CLUSTER LABELS")
print("="*50)
print(clusters)

print("\n")

# --------------------------
# Cluster Centers
# --------------------------

centers = scaler.inverse_transform(kmeans.cluster_centers_)

cluster_centers = pd.DataFrame(
    centers,
    columns=[
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
)

print("="*50)
print("CLUSTER CENTERS")
print("="*50)

print(cluster_centers)

print("\n")

# --------------------------
# Scatter Plot
# --------------------------

plt.figure(figsize=(10,6))

plt.scatter(
    X[:,0],
    X[:,1],
    c=clusters,
    cmap="rainbow",
    s=60
)

plt.scatter(
    centers[:,0],
    centers[:,1],
    marker="X",
    s=250,
    c="black",
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score (1-100)")

plt.legend()

plt.savefig("Customer_Clusters.png")

plt.show()

# --------------------------
# Silhouette Score Graph
# --------------------------

k_values = range(2,11)

scores = []

for k in k_values:

    km = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    labels = km.fit_predict(X_scaled)

    scores.append(
        silhouette_score(
            X_scaled,
            labels
        )
    )

plt.figure(figsize=(8,5))

plt.plot(
    k_values,
    scores,
    marker="o"
)

plt.title("Silhouette Score vs Number of Clusters")

plt.xlabel("Number of Clusters")

plt.ylabel("Silhouette Score")

plt.grid(True)

plt.savefig("Silhouette_Graph.png")

plt.show()

# --------------------------
# Final Silhouette Score
# --------------------------

score = silhouette_score(
    X_scaled,
    clusters
)

print("="*50)
print("FINAL SILHOUETTE SCORE")
print("="*50)

print(score)

print("\n")

print("="*50)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*50)