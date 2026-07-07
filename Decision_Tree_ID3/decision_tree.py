import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_graphviz
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib.pyplot as plt

# Animal dataset
data = {
    "Hair": [1, 0, 0, 0, 1, 0, 1, 0],
    "Feathers": [0, 1, 0, 0, 0, 1, 0, 0],
    "Eggs": [0, 1, 1, 1, 0, 1, 0, 1],
    "Milk": [1, 0, 0, 0, 1, 0, 1, 0],
    "Airborne": [0, 1, 0, 0, 0, 1, 0, 0],
    "Aquatic": [0, 0, 1, 1, 0, 0, 0, 1],
    "Class": [
        "Mammal",
        "Bird",
        "Fish",
        "Fish",
        "Mammal",
        "Bird",
        "Mammal",
        "Fish",
    ],
}

df = pd.DataFrame(data)

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

clf = DecisionTreeClassifier(criterion="entropy", random_state=42)
clf.fit(X_train, y_train)

plt.figure(figsize=(10, 6))
plot_tree(
    clf,
    feature_names=X.columns,
    class_names=clf.classes_,
    filled=True
)
plt.title("Decision Tree (ID3)")
plt.savefig("decision_tree.png")
plt.show()

export_graphviz(
    clf,
    out_file="decision_tree.dot",
    feature_names=X.columns,
    class_names=clf.classes_,
    filled=True,
    rounded=True
)

predictions = clf.predict(X_test)

print("Actual Classes:")
print(list(y_test))

print("\nPredicted Classes:")
print(list(predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nAccuracy Score:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

new_animals = pd.DataFrame({
    "Hair": [1, 0],
    "Feathers": [0, 1],
    "Eggs": [0, 1],
    "Milk": [1, 0],
    "Airborne": [0, 1],
    "Aquatic": [0, 0]
})

new_predictions = clf.predict(new_animals)

print("\nPredictions for New Animals:")
for i, animal in enumerate(new_predictions, 1):
    print(f"Animal {i}: {animal}")