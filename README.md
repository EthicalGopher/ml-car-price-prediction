```markdown path=/home/sankhya/Coding/Python/ML4/README.md start_line=1 end_line=38
# Car Price Prediction and Classification

This project contains two Python scripts for analyzing a car sales dataset:
- `regression.py`: Predicts car prices using regression models.
- `classify.py`: Classifies cars as "Sell Fast" or not using classification models.

## Dataset

Both scripts use the [Car-Price-Dataset](https://huggingface.co/datasets/VarunKumarGupta2003/Car-Price-Dataset) from HuggingFace. The dataset is loaded directly via the `hf://` protocol.

---

## 1. Regression (`regression.py`)

**Goal:** Predict the price of a car based on its features.

**Models Used:**
- Linear Regression (`sklearn.linear_model.LinearRegression`)
- K-Nearest Neighbors Regressor (`sklearn.neighbors.KNeighborsRegressor`)

**Workflow:**
1. Load and preprocess the data (drop categorical columns, handle missing values).
2. Split data into training and test sets.
3. Train both regression models.
4. Scale features for KNN.
5. Predict and evaluate using R² score.
6. Visualize predictions vs actual prices in `regression.png`.

---

## 2. Classification (`classify.py`)

**Goal:** Classify whether a car will "Sell Fast" (if its price is in the bottom 25%).

**Models Used:**
- Logistic Regression (`sklearn.linear_model.LogisticRegression`)
- Decision Tree Classifier (`sklearn.tree.DecisionTreeClassifier`)

**Workflow:**
1. Load and preprocess the data.
2. Create a binary "Sell Fast" label (1 if price < 25th percentile).
3. Split data into training and test sets.
4. Train both classifiers.
5. Predict and evaluate accuracy.
6. Visualize actual vs predicted labels in `classification.png`.

---

## Requirements

- Python 3.x
- pandas
- numpy
- scikit-learn
- matplotlib

Install dependencies with:
```bash
pip install pandas numpy scikit-learn matplotlib
```

---

## Outputs

- `regression.png`: Scatter plots of predicted vs actual prices for both models.
- `classification.png`: Scatter plots of predicted vs actual "Sell Fast" labels for both models.

---

## Usage

Run either script:
```bash
python regression.py
python classify.py

