# PW4 — Session A: Concrete Strength

## A1. Loading the Dataset

The Concrete Compressive Strength dataset was obtained from the UCI Machine Learning Repository using the `ucimlrepo` Python package.

The dataset contains 1030 observations, 8 input variables and 1 target variable.

### Dataset Variables

| Variable | Description | Unit |
|---|---|---|
| cement | Cement quantity | kg/m³ |
| slag | Blast furnace slag quantity | kg/m³ |
| ash | Fly ash quantity | kg/m³ |
| water | Water quantity | kg/m³ |
| superplastic | Superplasticizer quantity | kg/m³ |
| coarse_agg | Coarse aggregate quantity | kg/m³ |
| fine_agg | Fine aggregate quantity | kg/m³ |
| age | Concrete curing age | days |
| strength | Concrete compressive strength | MPa |

The original column names were replaced with shorter names while preserving their original order.

The target variable was converted from a one-column DataFrame into a pandas Series.

The renamed dataset was saved as `data/concrete.csv` for further analysis without requiring another internet download.

### Dataset Citation

Yeh, I. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository.

https://doi.org/10.24432/C5PK67

## A2. Data Cleaning and Exploration

The original dataset contained 1030 rows and 9 columns.

There were 25 duplicate rows and no missing values.

After removing duplicates, the dataset contained 1005 rows and 9 columns.

Duplicate rows can cause data leakage when splitting the dataset into training and testing sets. If identical observations appear in both sets, the model may be evaluated on data it has already seen during training. This can lead to overly optimistic performance results.

### Numerical Scales

The descriptive statistics show that the input variables have different numerical scales.

Coarse aggregate and fine aggregate have the largest mean values (974.38 and 772.69 kg/m³, respectively). Superplasticizer has a much smaller mean value of 6.03 kg/m³.

Therefore, feature scaling will be important for models that depend on distances or numerical optimization.

### Graph Analysis

The relationship between cement content and concrete strength is generally positive: higher cement content tends to be associated with greater compressive strength.

The relationship between curing age and concrete strength is also positive. Concrete generally becomes stronger as curing time increases.

## A3. Train/Test Split

The cleaned dataset was divided into training and testing sets using `train_test_split()`.

The test size was set to 0.2 (20%), and random_state was set to 42 to ensure reproducibility.

The resulting dataset contains:

- Training set: 804 observations.
- Testing set: 201 observations.

The training set is used to fit machine learning models, while the testing set is reserved for evaluating their performance on unseen data.

## A4. Linear Regression

A multiple linear regression model was trained using the eight input features to predict concrete compressive strength.

The dataset was divided into training and testing sets using an 80/20 split with `random_state=42`.

### Regression Equation

The fitted regression equation is:

Strength = -23.3893 + 0.11667 × cement + 0.09807 × slag + 0.08458 × ash - 0.13139 × water + 0.33148 × superplastic + 0.01552 × coarse_agg + 0.02065 × fine_agg + 0.11064 × age

### Model Evaluation

| Metric | Value |
|---|---:|
| Training RMSE | 10.0018 MPa |
| Testing RMSE | 11.1913 MPa |
| Testing MAE | 8.8953 MPa |
| Training R² | 0.6099 |
| Training Adjusted R² | 0.6059 |
| Testing R² | 0.5802 |

The model achieves a test R² of approximately 0.58, meaning that it explains about 58% of the variation in concrete compressive strength in the testing dataset.

The test RMSE is slightly higher than the training RMSE, which is expected because the model is evaluated on unseen observations.

The test MAE of approximately 8.90 MPa indicates the average absolute difference between predicted and actual concrete strength.

### Residual Analysis

A residual plot was generated to examine the prediction errors as a function of concrete age.

Residuals are calculated as the difference between actual and predicted strength:

Residual = Actual Strength - Predicted Strength

A good model should ideally produce residuals scattered randomly around zero, without a clear systematic pattern.

## A5 — Polynomial Regression

Polynomial regression models with degrees 1, 2, 3 and 4 were trained using PolynomialFeatures, StandardScaler and LinearRegression in a pipeline.

### Results

| Degree | Number of Features | Train RMSE | Test RMSE | Train R² | Train Adjusted R² | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 10.0018 | 11.1913 | 0.6099 | 0.6059 | 0.5802 |
| 2 | 44 | 6.9892 | 8.3080 | 0.8095 | 0.7984 | 0.7686 |
| 3 | 164 | 4.3961 | 5.9515 | 0.9246 | 0.9053 | 0.8813 |
| 4 | 494 | 2.3339 | 39.4096 | 0.9788 | 0.9448 | -4.2061 |

### Model Selection

Degree 3 provides the best test performance, with a Test RMSE of 5.95 MPa and a Test R² of 0.8813. It offers a good balance between model complexity and predictive accuracy.

Degree 4 shows severe overfitting. Although its training RMSE is only 2.33 MPa, its test RMSE increases to 39.41 MPa and its Test R² becomes negative.

### Overfitting and Number of Features

The number of polynomial features increases from 8 at degree 1 to 494 at degree 4. Since the training dataset contains only 804 observations, the degree 4 model has a very large number of features relative to the number of training samples.

Adjusted R² alone does not reliably protect against overfitting. This is demonstrated by the degree 4 model, which has a high training Adjusted R² of 0.9448 but very poor test performance.

The degree 3 model was therefore selected as the best model.

## A6 — Classification: KNN and Decision Tree

The continuous concrete strength target was converted into a binary classification problem using a threshold of 40 MPa.

- Class 0: strength < 40 MPa.
- Class 1: strength >= 40 MPa.

The dataset was split using an 80/20 train-test split with stratification. Both subsets retained the same class proportions: 64.18% for class 0 and 35.82% for class 1.

### K-Nearest Neighbors

KNN models were tested with K values of 1, 3, 5, 7, 15, 25, 51 and 101.

The best test accuracy was obtained with K = 7, reaching 83.58%. Feature scaling improved the test accuracy from 82.09% to 83.58%.

Five different random splits gave a mean test accuracy of 82.29%, with a standard deviation of 2.07 percentage points.

### Decision Tree

Decision trees were tested with different maximum depths.

The unrestricted tree achieved the highest test accuracy of 88.06%, but it contained 80 leaves and had a depth of 11. This makes it relatively complex.

A maximum depth of 5 was selected as a compromise between accuracy and interpretability. It achieved 84.58% test accuracy with only 26 leaves.

### Root Question and Physical Interpretation

The root question of the decision tree is:

age <= 42

Concrete age is a physically meaningful variable because concrete generally gains compressive strength as curing time increases.

The unrestricted tree provides higher test accuracy, but the depth-5 tree is simpler and easier to interpret.

### Conclusion

The unrestricted Decision Tree achieved the highest test accuracy (88.06%), while the depth-5 tree offered a more interpretable model with 84.58% accuracy.

KNN with K = 7 achieved 83.58% test accuracy. Feature scaling improved its performance.

## A7 — The Metrics That Matter

The selected KNN model (K = 7) and Decision Tree (maximum depth = 5) were evaluated using confusion matrices, accuracy, precision, recall and F1-score.

### Model Comparison

The KNN model achieved an accuracy of 83.58%, while the Decision Tree achieved 84.58%.

The Decision Tree had a higher recall (80.56%) and F1-score (78.91%). KNN had slightly higher precision (78.26%).

### False Positives and False Negatives

A false positive (FP) occurs when the model predicts that concrete reaches 40 MPa, although its actual strength is below 40 MPa.

A false negative (FN) occurs when the model predicts that concrete does not reach 40 MPa, although its actual strength is sufficient.

A false positive is particularly dangerous on a construction site because insufficiently strong concrete could be incorrectly accepted.

Precision is therefore an important metric because it measures the proportion of positive predictions that are correct.

### Threshold Comparison

The KNN model was evaluated using probability thresholds of 0.3, 0.5, 0.7 and 0.9.

At threshold 0.9, precision increased to 94.74%, while recall decreased to 25.00%. The number of false positives decreased from 15 at threshold 0.5 to only 1 at threshold 0.9.

A threshold of 0.9 was selected when prioritising the reduction of false positives.

The disadvantage is that many suitable concrete samples are classified as insufficiently strong. This is reflected in the lower recall.

### Conclusion

The Decision Tree achieved slightly better overall performance than KNN at the standard threshold of 0.5.

However, increasing the KNN threshold to 0.9 considerably reduced false positives. This demonstrates the trade-off between precision and recall.

In real construction applications, a machine learning prediction should not replace standard laboratory strength testing.

## A8 — Which Ingredients Matter? Feature Importance

Four approaches were used to evaluate feature importance:

1. Raw linear regression coefficients.
2. Standardized linear regression coefficients.
3. Decision Tree feature importance.
4. Permutation importance for KNN and Decision Tree.

### Comparison of Results

The raw coefficients ranked superplasticizer, water and cement as the three largest coefficients in absolute value.

After standardization, cement became the most important feature, followed by slag and age.

The Decision Tree assigned the highest importance to age (0.313), cement (0.253) and superplasticizer (0.164).

For KNN permutation importance, age (0.176), cement (0.165) and fine aggregate (0.081) were the leading features.

For Decision Tree permutation importance, superplasticizer (0.188), cement (0.170) and age (0.165) were the most important.

### Physical Interpretation

Age is an important predictor because concrete generally gains compressive strength as it cures.

Cement is also consistently important across the different methods.

Water has a negative raw regression coefficient, which is consistent with the general physical expectation that increasing the water-to-binder ratio can reduce concrete strength.

The results partially agree with concrete engineering knowledge: cement and age are consistently important. However, the importance rankings differ between methods.

### Limitations

Feature importance does not prove causation. A high importance score does not necessarily mean that directly changing an ingredient will produce the predicted change in concrete strength.

Correlations between input variables and interactions between ingredients can also affect the rankings.

### Conclusion

Age and cement are among the most consistently important features. Superplasticizer is also important, particularly for the Decision Tree.

Different feature importance methods produce different rankings because they measure different aspects of the relationship between inputs and concrete strength.

## Bonus — Let Physics Choose the Features

A physics-informed Linear Regression model was created using two transformations based on concrete engineering knowledge:

- Age was replaced by its natural logarithm, `log(age)`, because concrete strength generally increases approximately logarithmically with curing time.
- Water was replaced by the water-to-binder ratio:

  `w/b = water / (cement + slag + ash)`

The model used 8 features and achieved the following results:

- Training R²: 0.815264
- Test R²: 0.806371
- Number of features: 8

### Comparison with Polynomial Regression

| Model | Number of Features | Test R² |
|---|---:|---:|
| Physics-informed Linear Regression | 8 | 0.806371 |
| Polynomial Regression (Degree 3) | 164 | 0.881268 |

Polynomial Regression achieved a higher test R² (0.881268) than the physics-informed model (0.806371). However, it required 164 features instead of only 8.

### Conclusion

The results show that domain knowledge can improve a simple model by selecting physically meaningful features. The physics-informed model achieved good predictive performance with far fewer features.

However, Polynomial Regression performed better because its additional features allowed it to capture more complex relationships in the data.

This demonstrates a trade-off between model simplicity and flexibility. Domain knowledge helps build interpretable models, while more flexible models can capture complex patterns but require more features and may be more prone to overfitting.
