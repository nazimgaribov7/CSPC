import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/concrete.csv")

print("A2 - DATASET INSPECTION")
print("Dataset shape:")
print(df.shape)

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum())

df = df.drop_duplicates().copy()

print("\nDataset shape after removing duplicates:")
print(df.shape)

print("\nDataset description:")
print(df.describe())

plt.figure()
plt.scatter(df["cement"], df["strength"])
plt.xlabel("Cement (kg/m3)")
plt.ylabel("Strength (MPa)")
plt.title("Concrete Strength vs Cement")
plt.savefig("figures/strength_vs_cement.png")
plt.close()

plt.figure()
plt.scatter(df["age"], df["strength"])
plt.xlabel("Age (days)")
plt.ylabel("Strength (MPa)")
plt.title("Concrete Strength vs Age")
plt.savefig("figures/strength_vs_age.png")
plt.close()

X = df.drop(columns=["strength"])
y = df["strength"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nA3 - TRAIN TEST SPLIT")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training targets:", y_train.shape)
print("Testing targets:", y_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

n = len(X_train)
p = X_train.shape[1]

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

adjusted_r2 = 1 - (1 - train_r2) * (n - 1) / (n - p - 1)

print("\nA4 - LINEAR REGRESSION")
print("Intercept:", model.intercept_)

print("\nCoefficients:")
for feature, coefficient in zip(X.columns, model.coef_):
    print(feature, ":", coefficient)

print("\nTrain RMSE:", train_rmse)
print("Test RMSE:", test_rmse)
print("Test MAE:", test_mae)
print("Train R2:", train_r2)
print("Train Adjusted R2:", adjusted_r2)
print("Test R2:", test_r2)

residuals = y_test - y_test_pred

plt.figure()
plt.scatter(X_test["age"], residuals)
plt.xscale("log")
plt.axhline(0)
plt.xlabel("Age (days, logarithmic scale)")
plt.ylabel("Residuals (MPa)")
plt.title("Residuals vs Age")
plt.savefig("figures/residuals_vs_age.png")
plt.close()

print("\nA5 - POLYNOMIAL REGRESSION")

degrees = [1, 2, 3, 4]
polynomial_results = []

for degree in degrees:
    poly = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )

    poly.fit(X_train, y_train)

    y_train_poly = poly.predict(X_train)
    y_test_poly = poly.predict(X_test)

    p_poly = poly[0].n_output_features_

    train_poly_rmse = np.sqrt(
        mean_squared_error(y_train, y_train_poly)
    )
    test_poly_rmse = np.sqrt(
        mean_squared_error(y_test, y_test_poly)
    )

    train_poly_r2 = r2_score(y_train, y_train_poly)
    test_poly_r2 = r2_score(y_test, y_test_poly)

    train_poly_adjusted_r2 = 1 - (
        (1 - train_poly_r2) * (len(X_train) - 1) /
        (len(X_train) - p_poly - 1)
    )

    polynomial_results.append({
        "Degree": degree,
        "Features": p_poly,
        "Train RMSE": train_poly_rmse,
        "Test RMSE": test_poly_rmse,
        "Train R2": train_poly_r2,
        "Train Adjusted R2": train_poly_adjusted_r2,
        "Test R2": test_poly_r2
    })

results_df = pd.DataFrame(polynomial_results)

print("\nPolynomial regression results:")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/polynomial_regression_metrics.csv",
    index=False
)

plt.figure()
plt.plot(
    degrees,
    results_df["Train RMSE"],
    marker="o",
    label="Train RMSE"
)
plt.plot(
    degrees,
    results_df["Test RMSE"],
    marker="o",
    label="Test RMSE"
)
plt.xlabel("Polynomial Degree")
plt.ylabel("RMSE (MPa)")
plt.title("Polynomial Regression: RMSE vs Degree")
plt.xticks(degrees)
plt.legend()
plt.savefig("figures/polynomial_regression_rmse.png")
plt.close()

print("\nA5 plot saved to figures/polynomial_regression_rmse.png")

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

print("\nA6 - CLASSIFICATION: KNN AND DECISION TREE")

y_class = (df["strength"] >= 40).astype(int)

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X,
    y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)

print("\nClass proportions:")
print(y_class.value_counts(normalize=True))

print("\nTraining class proportions:")
print(c_train.value_counts(normalize=True))

print("\nTesting class proportions:")
print(c_test.value_counts(normalize=True))

print("\nKNN CLASSIFICATION")

k_values = [1, 3, 5, 7, 15, 25, 51, 101]
knn_results = []

for k in k_values:
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    knn.fit(Xc_train, c_train)

    train_accuracy = knn.score(Xc_train, c_train)
    test_accuracy = knn.score(Xc_test, c_test)

    knn_results.append({
        "K": k,
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_accuracy
    })

knn_df = pd.DataFrame(knn_results)

print("\nKNN results:")
print(knn_df.to_string(index=False))

knn_df.to_csv("results/knn_metrics.csv", index=False)

best_index = knn_df["Test Accuracy"].idxmax()
best_k = int(knn_df.loc[best_index, "K"])

print("\nSelected K:", best_k)

scaled_knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=best_k)
)

scaled_knn.fit(Xc_train, c_train)
scaled_accuracy = scaled_knn.score(Xc_test, c_test)

unscaled_knn = KNeighborsClassifier(n_neighbors=best_k)
unscaled_knn.fit(Xc_train, c_train)
unscaled_accuracy = unscaled_knn.score(Xc_test, c_test)

print("\nKNN scaling comparison:")
print("Scaled test accuracy:", scaled_accuracy)
print("Unscaled test accuracy:", unscaled_accuracy)

plt.figure()
plt.plot(
    k_values,
    knn_df["Train Accuracy"],
    marker="o",
    label="Train Accuracy"
)
plt.plot(
    k_values,
    knn_df["Test Accuracy"],
    marker="o",
    label="Test Accuracy"
)
plt.xscale("log")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs K")
plt.legend()
plt.savefig("figures/knn_accuracy.png")
plt.close()

print("\nKNN results for five random splits:")

five_split_results = []

for seed in range(5):
    X_train_seed, X_test_seed, y_train_seed, y_test_seed = train_test_split(
        X,
        y_class,
        test_size=0.2,
        random_state=seed,
        stratify=y_class
    )

    knn_seed = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=best_k)
    )

    knn_seed.fit(X_train_seed, y_train_seed)

    accuracy = knn_seed.score(X_test_seed, y_test_seed)

    five_split_results.append({
        "Random State": seed,
        "Test Accuracy": accuracy
    })

five_df = pd.DataFrame(five_split_results)

print(five_df.to_string(index=False))
print("Mean accuracy:", five_df["Test Accuracy"].mean())
print("Accuracy standard deviation:", five_df["Test Accuracy"].std())

five_df.to_csv("results/knn_five_splits.csv", index=False)

print("\nDECISION TREE CLASSIFICATION")

depth_values = [1, 2, 3, 4, 5, 6, 8, None]
tree_results = []

for depth in depth_values:
    tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=depth,
        min_samples_leaf=1,
        random_state=0
    )

    tree.fit(Xc_train, c_train)

    train_accuracy = tree.score(Xc_train, c_train)
    test_accuracy = tree.score(Xc_test, c_test)

    tree_results.append({
        "Max Depth": str(depth),
        "Leaves": tree.get_n_leaves(),
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_accuracy
    })

tree_df = pd.DataFrame(tree_results)

print("\nDecision tree results:")
print(tree_df.to_string(index=False))

tree_df.to_csv("results/decision_tree_metrics.csv", index=False)

plt.figure()
plt.plot(
    range(len(depth_values)),
    tree_df["Train Accuracy"],
    marker="o",
    label="Train Accuracy"
)
plt.plot(
    range(len(depth_values)),
    tree_df["Test Accuracy"],
    marker="o",
    label="Test Accuracy"
)
plt.xticks(
    range(len(depth_values)),
    [str(d) for d in depth_values]
)
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Accuracy vs Depth")
plt.legend()
plt.savefig("figures/decision_tree_accuracy.png")
plt.close()

best_tree_index = tree_df["Test Accuracy"].idxmax()
best_depth = depth_values[best_tree_index]

selected_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=best_depth,
    min_samples_leaf=1,
    random_state=0
)

selected_tree.fit(Xc_train, c_train)

print("\nSelected tree depth:", best_depth)
print("Tree depth:", selected_tree.get_depth())
print("Number of leaves:", selected_tree.get_n_leaves())

print("\nTop two levels of the decision tree:")
print(
    export_text(
        selected_tree,
        feature_names=list(X.columns),
        max_depth=2
    )
)

print("\nA6 plots and tables saved.")

from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

chosen_knn = scaled_knn

chosen_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    min_samples_leaf=1,
    random_state=0
)

chosen_tree.fit(Xc_train, c_train)

models = {
    "KNN (K=7)": chosen_knn,
    "Decision Tree (depth=5)": chosen_tree
}

metrics_results = []

for name, model in models.items():
    predictions = model.predict(Xc_test)

    tn, fp, fn, tp = confusion_matrix(c_test, predictions).ravel()

    metrics_results.append({
        "Model": name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Accuracy": accuracy_score(c_test, predictions),
        "Precision": precision_score(c_test, predictions, zero_division=0),
        "Recall": recall_score(c_test, predictions, zero_division=0),
        "F1": f1_score(c_test, predictions, zero_division=0)
    })

metrics_df = pd.DataFrame(metrics_results)

print("\nA7 - CLASSIFICATION METRICS")
print(metrics_df.to_string(index=False))

metrics_df.to_csv("results/A metrics.csv", index=False)

threshold_results = []

thresholds = [0.3, 0.5, 0.7, 0.9]

for threshold in thresholds:
    probabilities = chosen_knn.predict_proba(Xc_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(c_test, predictions).ravel()

    threshold_results.append({
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": precision_score(c_test, predictions, zero_division=0),
        "Recall": recall_score(c_test, predictions, zero_division=0)
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nKNN - THRESHOLD COMPARISON")
print(threshold_df.to_string(index=False))

threshold_df.to_csv("results/knn_threshold_metrics.csv", index=False)

for threshold in thresholds:
    probabilities = chosen_knn.predict_proba(Xc_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    print(f"\nConfusion Matrix - KNN, threshold={threshold}")
    print(confusion_matrix(c_test, predictions))

from sklearn.inspection import permutation_importance

raw_model = LinearRegression()
raw_model.fit(X_train, y_train)

standardized_model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)
standardized_model.fit(X_train, y_train)

raw_coefficients = raw_model.coef_
standardized_coefficients = standardized_model[-1].coef_

tree_importances = chosen_tree.feature_importances_

knn_permutation = permutation_importance(
    chosen_knn,
    Xc_test,
    c_test,
    scoring="f1",
    n_repeats=20,
    random_state=0
)

tree_permutation = permutation_importance(
    chosen_tree,
    Xc_test,
    c_test,
    scoring="f1",
    n_repeats=20,
    random_state=0
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Raw Coefficient": raw_coefficients,
    "Standardized Coefficient": standardized_coefficients,
    "Tree Importance": tree_importances,
    "KNN Permutation Mean": knn_permutation.importances_mean,
    "KNN Permutation Std": knn_permutation.importances_std,
    "Tree Permutation Mean": tree_permutation.importances_mean,
    "Tree Permutation Std": tree_permutation.importances_std
})

print("\nA8 - FEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

importance_df.to_csv("results/feature_importance.csv", index=False)

print("\nRanking by absolute raw coefficients:")
print(
    importance_df.assign(
        Importance=importance_df["Raw Coefficient"].abs()
    ).sort_values("Importance", ascending=False)[["Feature", "Importance"]]
)

print("\nRanking by absolute standardized coefficients:")
print(
    importance_df.assign(
        Importance=importance_df["Standardized Coefficient"].abs()
    ).sort_values("Importance", ascending=False)[["Feature", "Importance"]]
)

plot_data = importance_df.set_index("Feature")

plot_data["Standardized Coefficient"].abs().sort_values().plot(
    kind="barh",
    figsize=(9, 6),
    title="Standardized Coefficient Importance"
)
plt.xlabel("Absolute standardized coefficient")
plt.tight_layout()
plt.savefig("figures/standardized_importance.png", dpi=300)
plt.show()

plot_data["Tree Importance"].sort_values().plot(
    kind="barh",
    figsize=(9, 6),
    title="Decision Tree Feature Importance"
)
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("figures/tree_importance.png", dpi=300)
plt.show()

plot_data[["KNN Permutation Mean", "Tree Permutation Mean"]].plot(
    kind="barh",
    figsize=(10, 6),
    title="Permutation Importance Comparison"
)
plt.xlabel("Decrease in F1-score")
plt.tight_layout()
plt.savefig("figures/permutation_importance.png", dpi=300)
plt.show()

X_physics = X.drop(columns=["water", "age"]).copy()

X_physics["water_binder_ratio"] = X["water"] / (
    X["cement"] + X["slag"] + X["ash"]
)

X_physics["log_age"] = np.log(X["age"])

X_physics_train, X_physics_test, y_physics_train, y_physics_test = train_test_split(
    X_physics,
    y,
    test_size=0.2,
    random_state=42
)

physics_model = LinearRegression()
physics_model.fit(X_physics_train, y_physics_train)

physics_train_r2 = physics_model.score(X_physics_train, y_physics_train)
physics_test_r2 = physics_model.score(X_physics_test, y_physics_test)

bonus_results = pd.DataFrame({
    "Model": ["Physics-informed Linear Regression", "Polynomial Regression Degree 3"],
    "Number of Features": [X_physics.shape[1], 164],
    "Test R2": [physics_test_r2, 0.881268]
})

print("\nBONUS - PHYSICS-INFORMED MODEL")
print("Features:", list(X_physics.columns))
print("Number of features:", X_physics.shape[1])
print("Train R2:", physics_train_r2)
print("Test R2:", physics_test_r2)
print("\nComparison:")
print(bonus_results.to_string(index=False))

bonus_results.to_csv("results/bonus_comparison.csv", index=False)
