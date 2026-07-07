import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

transactions = [
    ["Milk", "Bread", "Eggs"],
    ["Milk", "Bread"],
    ["Milk", "Butter"],
    ["Bread", "Butter"],
    ["Milk", "Bread", "Butter"],
    ["Eggs", "Bread"],
    ["Milk", "Eggs"],
    ["Milk", "Bread", "Butter", "Eggs"],
    ["Butter", "Eggs"],
    ["Milk", "Bread"]
]

te = TransactionEncoder()
data = te.fit(transactions).transform(transactions)
df = pd.DataFrame(data, columns=te.columns_)

support = float(input("Enter minimum support (e.g. 0.3): "))
metric = input("Enter metric (confidence/lift): ").lower()

frequent = apriori(df, min_support=support, use_colnames=True)

print("\nFrequent Itemsets")
print(frequent)

rules = association_rules(frequent, metric=metric, min_threshold=0.5)

print("\nAssociation Rules")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])