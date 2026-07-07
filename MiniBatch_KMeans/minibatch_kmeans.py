from sklearn.datasets import make_blobs
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt

X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

model = MiniBatchKMeans(
    n_clusters=4,
    random_state=42,
    batch_size=20
)

model.fit(X)

print("Cluster Centroids:")
print(model.cluster_centers_)

plt.scatter(X[:, 0], X[:, 1], c=model.labels_)
plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    marker='X',
    s=200
)
plt.title("Mini-Batch K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

new_points = [
    [2, 3],
    [-5, 8],
    [6, -7]
]

predictions = model.predict(new_points)

print("\nCluster Assignments for New Data Points:")
for point, cluster in zip(new_points, predictions):
    print(f"{point} -> Cluster {cluster}")