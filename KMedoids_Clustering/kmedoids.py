from sklearn.datasets import make_blobs
from sklearn_extra.cluster import KMedoids
import matplotlib.pyplot as plt

X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

model = KMedoids(
    n_clusters=4,
    random_state=42
)

model.fit(X)

print("Medoids:")
print(model.cluster_centers_)

print("\nCluster Labels:")
print(model.labels_)

plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="viridis", s=30)
plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    c="red",
    marker="X",
    s=200
)
plt.title("K-Medoids Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.savefig("kmedoids_clusters.png")
plt.show()

new_points = [
    [2, 3],
    [-5, 8],
    [6, -7]
]

predictions = model.predict(new_points)

print("\nCluster Assignments:")
for point, cluster in zip(new_points, predictions):
    print(f"{point} -> Cluster {cluster}")