import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

df.iloc[0:5, 0] = np.nan

df_fill = df.fillna(df.median())
df_drop = df.dropna()

def outlier_remove(data):
    z = np.abs((data - data.mean()) / data.std())
    return data[(z < 3).all(axis=1)]

df_out = outlier_remove(df_fill)

df_duplicate = pd.concat([df_out, df_out.iloc[:5]])
df_final = df_duplicate.drop_duplicates().copy()

sample1 = df_final.sample(5, replace=False, random_state=1)
sample2 = df_final.sample(5, replace=True, random_state=1)

df_final["Width_Bin"] = pd.cut(
    df_final["mean radius"],
    bins=4,
    labels=["Low", "Medium", "High", "Very High"]
)

df_final["Freq_Bin"] = pd.qcut(
    df_final["mean radius"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)

summary = pd.DataFrame({
    "Stage": [
        "Original",
        "Missing Filled",
        "Missing Removed",
        "Outliers Removed",
        "Duplicates Removed"
    ],
    "Rows": [
        len(df),
        len(df_fill),
        len(df_drop),
        len(df_out),
        len(df_final)
    ]
})

print("\nSummary")
print(summary)

print("\nSample Without Replacement")
print(sample1[["mean radius", "mean texture", "mean area"]])

print("\nSample With Replacement")
print(sample2[["mean radius", "mean texture", "mean area"]])

print("\nDiscretization")
print(df_final[["mean radius", "Width_Bin", "Freq_Bin"]].head())