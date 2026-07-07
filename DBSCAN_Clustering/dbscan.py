import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

X = np.array([
    [1, 2], [2, 2], [2, 3], [8, 7], [8, 8], [25, 80],
    [1, 0.6], [9, 11], [8, 2], [10, 2], [9, 3], [25, 79]
])

plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1])
plt.title("Original Dataset")
plt.xlabel("X")
plt.ylabel("Y")
plt.savefig("dbscan_original.png")
plt.show()

model = DBSCAN(eps=3, min_samples=2)
labels = model.fit_predict(X)

print("Cluster Labels:")
print(labels)

plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=80)
plt.title("DBSCAN Clustering")
plt.xlabel("X")
plt.ylabel("Y")
plt.colorbar(label="Cluster ID")
plt.savefig("dbscan_clusters.png")
plt.show()dbscan.py