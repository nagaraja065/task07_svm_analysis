# Cell 1: Imports & settings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, RocCurveDisplay
)

sns.set_theme(style="whitegrid")
%matplotlib inline

# Create outputs folder for saved plots
os.makedirs("outputs", exist_ok=True)
# Cell 2: Load dataset (Breast Cancer from sklearn)
data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
# target: 0=malignant, 1=benign
print("Shape:", df.shape)
print("Features:", data.feature_names[:6], "...")
df.head()
# Cell 3: Quick EDA
print("Target distribution:\n", df.target.value_counts())
df.describe().T.iloc[:8]  # show a subset of numeric summary

# Check missing values (there shouldn't be any in this dataset)
print("\nMissing values:\n", df.isnull().sum().sum())
# Cell 4: Choose 2 features for visualization + prepare X,y
# Pick two widely-used features for visualization (mean radius, mean texture)
feat1 = "mean radius"
feat2 = "mean texture"

X = df[[feat1, feat2]].values
y = df.target.values

# Train-test split (stratify to keep class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Scale features (important for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("Train shape:", X_train_scaled.shape, "Test shape:", X_test_scaled.shape)
# Helper function: plot decision boundary for a fitted classifier (2D)
def plot_decision_boundary(clf, X, y, ax=None, title="", savepath=None, cmap="coolwarm"):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8,6))
    else:
        fig = ax.figure

    # define grid
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                         np.linspace(y_min, y_max, 500))
    grid = np.c_[xx.ravel(), yy.ravel()]

    # prediction on grid (use decision_function or predict)
    try:
        Z = clf.predict(grid)
    except Exception:
        # if pipeline/scaler required, ensure grid is scaled appropriately outside
        Z = clf.predict(grid)

    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=cmap)

    # scatter points
    scatter = ax.scatter(X[:,0], X[:,1], c=y, s=40, edgecolor='k', cmap=cmap)
    ax.set_xlabel(feat1)
    ax.set_ylabel(feat2)
    ax.set_title(title)
    legend1 = ax.legend(*scatter.legend_elements(), title="Class (0=malignant,1=benign)")
    ax.add_artist(legend1)

    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches="tight")
    return ax
# Cell 5: Train a Linear SVM (on 2 features)
svc_linear = SVC(kernel="linear", C=1.0, random_state=42)
svc_linear.fit(X_train_scaled, y_train)

# Evaluate on test set
y_pred_lin = svc_linear.predict(X_test_scaled)
print("Linear SVM Test accuracy:", accuracy_score(y_test, y_pred_lin))
print(classification_report(y_test, y_pred_lin))

# Save decision boundary (remember to plot using scaled axes)
# For plotting, build scaled grid range using scaled X (so axis labels correspond to scaled units).
ax = plot_decision_boundary(svc_linear, X_train_scaled, y_train, title="Linear SVM — train (scaled)",
                            savepath="outputs/linear_svm_boundary_train.png")
plt.show()
# Cell 6: Train an RBF SVM (default params)
svc_rbf = SVC(kernel="rbf", C=1.0, gamma='scale', random_state=42)
svc_rbf.fit(X_train_scaled, y_train)

y_pred_rbf = svc_rbf.predict(X_test_scaled)
print("RBF SVM Test accuracy:", accuracy_score(y_test, y_pred_rbf))
print(classification_report(y_test, y_pred_rbf))

ax = plot_decision_boundary(svc_rbf, X_train_scaled, y_train, title="RBF SVM — train (scaled)",
                            savepath="outputs/rbf_svm_boundary_train.png")
plt.show()
# Cell 7: Hyperparameter tuning (GridSearch) for RBF kernel
param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1]
}
svc = SVC(kernel="rbf", probability=False, random_state=42)
grid_rbf = GridSearchCV(svc, param_grid, cv=5, scoring="accuracy", n_jobs=-1, refit=True)
grid_rbf.fit(X_train_scaled, y_train)

print("Best params (RBF):", grid_rbf.best_params_)
print("Best CV score (RBF):", grid_rbf.best_score_)

# Visualize CV results as a heatmap
cv_results = pd.DataFrame(grid_rbf.cv_results_)
scores_pivot = cv_results.pivot(index='param_C', columns='param_gamma', values='mean_test_score')
plt.figure(figsize=(6,5))
sns.heatmap(scores_pivot, annot=True, fmt=".3f", cmap="viridis")
plt.title("GridSearchCV mean_test_score (RBF)")
plt.savefig("outputs/gridsearch_rbf_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
# Cell 8: Evaluate best RBF model on test set
best_rbf = grid_rbf.best_estimator_
y_pred_best = best_rbf.predict(X_test_scaled)
print("Best RBF test accuracy:", accuracy_score(y_test, y_pred_best))
print(classification_report(y_test, y_pred_best))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
print("Confusion matrix:\n", cm)

# ROC curve (use decision_function)
y_scores = best_rbf.decision_function(X_test_scaled)
fpr, tpr, _ = roc_curve(y_test, y_scores)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Best RBF)")
plt.legend(loc="lower right")
plt.savefig("outputs/roc_best_rbf.png", dpi=150, bbox_inches="tight")
plt.show()
# Cell 9: Hyperparameter tuning (Linear kernel — tune C)
param_grid_lin = {"C": [0.01, 0.1, 1, 10, 100]}
svc_lin = SVC(kernel="linear", random_state=42)
grid_lin = GridSearchCV(svc_lin, param_grid_lin, cv=5, scoring="accuracy", n_jobs=-1, refit=True)
grid_lin.fit(X_train_scaled, y_train)

print("Best params (Linear):", grid_lin.best_params_)
print("Best CV score (Linear):", grid_lin.best_score_)

best_lin = grid_lin.best_estimator_
y_pred_lin_best = best_lin.predict(X_test_scaled)
print("Best Linear test accuracy:", accuracy_score(y_test, y_pred_lin_best))
print(classification_report(y_test, y_pred_lin_best))

# Decision boundary for best linear
ax = plot_decision_boundary(best_lin, X_train_scaled, y_train, title="Best Linear SVM — train (scaled)",
                            savepath="outputs/best_linear_boundary_train.png")
plt.show()
# Cell 10: Cross-validation summary on full dataset (optional)
from sklearn.model_selection import cross_val_score
svc_full = SVC(kernel="rbf", C=grid_rbf.best_params_['C'], gamma=grid_rbf.best_params_['gamma'], random_state=42)
scores = cross_val_score(svc_full, scaler.fit_transform(X), y, cv=5, scoring="accuracy")
print("5-fold CV accuracy (best RBF on full dataset):", scores, "mean:", scores.mean())
