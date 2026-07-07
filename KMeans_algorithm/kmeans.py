import numpy as np
from sklearn.cluster import KMeans

# Movie ratings dataset (rows = users, columns = movie ratings)
ratings = np.array([
    [5, 4, 1],
    [4, 5, 1],
    [5, 5, 2],
    [1, 2, 5],
    [2, 1, 4],
    [1, 1, 5],
    [3, 3, 3],
    [4, 4, 2]
])

# Train K-Means model
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(ratings)

# Display cluster centroids
print("Cluster Centroids:")
print(kmeans.cluster_centers_)

# Display cluster assigned to each user
print("\nCluster Labels:")
for i, label in enumerate(kmeans.labels_):
    print(f"User {i + 1}: Cluster {label}")

# New user ratings
new_users = np.array([
    [5, 4, 1],
    [1, 2, 5],
    [3, 3, 3]
])

predictions = kmeans.predict(new_users)

print("\nNew User Cluster Assignments:")
for i, cluster in enumerate(predictions):
    print(f"New User {i + 1}: Cluster {cluster}")