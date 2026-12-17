# PW4 — Machine Learning and Data Analysis


Analyzed the Concrete Compressive Strength dataset from the UCI Machine Learning Repository.

### Dataset
- Original observations: 1030
- Duplicate rows removed: 25
- Observations after cleaning: 1005
- Missing values: 0

### Regression
- Linear Regression: test R² = 0.580
- Polynomial Regression (degree 2): test R² = 0.769
- Polynomial Regression (degree 3): test R² = 0.881
- Polynomial Regression (degree 4) showed overfitting.

### Classification
- K-Nearest Neighbors (KNN): test accuracy = 0.836
- Decision Tree: test accuracy = 0.881

## Part 2: Wine Dataset and Dimensionality Reduction

Used the Wine dataset from scikit-learn.

### Dataset
- 178 observations
- 13 numerical features
- 3 classes

### Principal Component Analysis (PCA)
- Standardized the features before PCA.
- The first two principal components explained 55.41% of the total variance.
- Eight components were required to explain 90% of the variance.

### K-means Clustering
- Number of clusters: 3
- Compared clustering results using raw and standardized features.
- Standardized features produced better agreement with the original classes (0.9663).

## Part 3: Workflow Automation

Created a Snakemake workflow to organize and automate the analysis.

The workflow includes:
- Dataset preparation.
- Concrete dataset analysis.
- Wine dataset analysis.
- Generation of result tables and figures.

## Tools and Libraries

Python, pandas, NumPy, Matplotlib, scikit-learn, ucimlrepo, and Snakemake.

## Conclusion

This project explored regression, classification, dimensionality reduction, and clustering. It also demonstrated how Snakemake can organize analytical tasks into a reproducible workflow.
