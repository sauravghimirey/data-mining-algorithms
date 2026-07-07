import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

data = {
    "Hair": [1, 0, 0, 0, 1, 0, 1, 0],
    "Feathers": [0, 1, 0, 0, 0, 1, 0, 0],
    "Eggs": [0, 1, 1, 1, 0, 1, 0, 1],
    "Milk": [1, 0, 0, 0, 1, 0, 1, 0],
    "Airborne": [0, 1, 0, 0, 0, 1, 0, 0],
    "Aquatic": [0, 0, 1, 1, 0, 0, 0, 1]
}

animals = [
    "Dog",
    "Eagle",
    "Shark",
    "Salmon",
    "Cat",
    "Parrot",
    "Cow",
    "Tuna"
]

df = pd.DataFrame(data, index=animals)

methods = ["single", "complete", "average", "centroid", "ward"]

for method in methods:
    plt.figure(figsize=(8, 5))
    Z = linkage(df, method=method)
    dendrogram(Z, labels=df.index.tolist())
    plt.title(f"{method.capitalize()} Linkage")
    plt.xlabel("Animals")
    plt.ylabel("Distance")
    plt.savefig(f"{method}_dendrogram.png")
    plt.show()