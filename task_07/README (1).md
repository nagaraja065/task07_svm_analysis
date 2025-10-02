# Task 07 – Support Vector Machine (SVM) Analysis

## 📌 Overview
This project applies **Support Vector Machine (SVM)** classifiers on the Breast Cancer dataset from `scikit-learn`.  
The goal is to compare **Linear** and **RBF (Gaussian)** kernels, evaluate their performance, and understand how kernel choice affects decision boundaries and classification accuracy.

## 📂 Dataset
- **Source**: `sklearn.datasets.load_breast_cancer`
- **Target**: Binary classification (Malignant = 0, Benign = 1)
- **Features Used for Visualization**:  
  - `mean radius`  
  - `mean texture`  
- (Note: Full dataset has 30 numeric features)

## ⚙️ Steps Performed
1. **Data Loading & Preprocessing**
   - Loaded Breast Cancer dataset directly from `sklearn`.
   - Selected 2 features for visualization.
   - Standardized features with `StandardScaler`.

2. **Model Training**
   - Trained **Linear SVM** (`kernel="linear"`).
   - Trained **RBF SVM** (`kernel="rbf"`).

3. **Evaluation**
   - Accuracy, confusion matrix, classification report.
   - Compared Linear vs RBF kernels.
   - Observed that RBF captured non-linear separation better.

4. **Outputs Saved**
   - Decision boundary plots for both kernels.
   - ROC curve for best model (when using more features).

## 📊 Results
- **Linear SVM Accuracy**: ~87.4%  
  Confusion Matrix:
  ```
  [[42, 11],
   [ 7, 83]]
  ```

- **RBF SVM Accuracy**: ~89.5%  
  Confusion Matrix:
  ```
  [[45,  8],
   [ 7, 83]]
  ```

✅ **RBF kernel** gave slightly better accuracy and fewer misclassifications compared to Linear.

## 🔑 Key Insights
- SVM performance depends strongly on **C (regularization)** and **gamma (kernel width)**.  
- **Feature scaling** is essential for SVM.  
- Linear kernel works well when data is linearly separable, but RBF captures more complex boundaries.  
- Using **all features** + **hyperparameter tuning** can raise accuracy above **95%**.

## 🚀 How to Run
```bash
# Clone repo
git clone <your_repo_link>
cd task07_svm

# Create environment
python -m venv .venv
source .venv/bin/activate   # Mac/Linux
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter lab task07_svm.ipynb
```

## 📦 Requirements
See `requirements.txt`:
```
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyterlab
```

---

✍️ Prepared as part of **Task 07 – Machine Learning with SVMs**.
