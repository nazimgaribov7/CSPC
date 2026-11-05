import os
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)

X = concrete.data.features
y = concrete.data.targets

print("DATASET METADATA:")
print(concrete.metadata)

print("\nDATASET VARIABLES:")
print(concrete.variables)

X = X.copy()
X.columns = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age"
]

y = y.iloc[:, 0].rename("strength")

print("\nNEW FEATURE NAMES:")
print(X.columns.tolist())

print("\nTARGET NAME:")
print(y.name)

os.makedirs("data", exist_ok=True)

X.assign(strength=y).to_csv("data/concrete.csv", index=False)

print("\nDataset successfully saved!")
print("Dataset shape:", X.shape)
print("Target shape:", y.shape)
