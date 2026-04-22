import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# LOAD DATA
# -----------------------------
dataset = pd.read_csv('Telco-Customer-Churn.csv')

print(dataset.head())
print(dataset.info())
print(dataset.describe())

# -----------------------------
# VISUALIZATION
# -----------------------------
sns.countplot(x='Churn', data=dataset)
plt.title('Churn Distribution')
plt.show()

# -----------------------------
# DATA CLEANING
# -----------------------------
dataset['TotalCharges'] = pd.to_numeric(dataset['TotalCharges'], errors='coerce')
dataset['TotalCharges'] = dataset['TotalCharges'].fillna(dataset['TotalCharges'].median())

dataset['Churn'] = dataset['Churn'].map({'Yes': 1, 'No': 0})
dataset.drop('customerID', axis=1, inplace=True)

# Save original BEFORE encoding
original_dataset = dataset.copy()

# -----------------------------
# ENCODING (for training visuals only)
# -----------------------------
dataset = pd.get_dummies(dataset, drop_first=True)

# -----------------------------
# SPLIT
# -----------------------------
from sklearn.model_selection import train_test_split

X = dataset.drop('Churn', axis=1)
y = dataset['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# SMOTE
# -----------------------------
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("After SMOTE:", np.bincount(y_train))

# -----------------------------
# SCALING
# -----------------------------
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# MODELS
# -----------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

lr = LogisticRegression(max_iter=2000, random_state=42)
lr.fit(X_train_scaled, y_train)

# RF tuning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring='roc_auc',
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_rf = grid.best_estimator_
print("Best RF Params:", grid.best_params_)

models = {
    "Logistic Regression": lr,
    "Random Forest": best_rf,
}

# -----------------------------
# EVALUATION
# -----------------------------
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix

THRESHOLD = 0.3

for name, model in models.items():
    print(f"\n{name}")

    if name == "Logistic Regression":
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_prob = model.predict_proba(X_test)[:, 1]

    y_pred = (y_prob > THRESHOLD).astype(int)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
    print(classification_report(y_test, y_pred))

    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

    plt.figure()
    plt.plot(thresholds, precision[:-1], label="Precision")
    plt.plot(thresholds, recall[:-1], label="Recall")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title(f"Precision vs Recall ({name})")
    plt.legend()
    plt.show()

# -----------------------------
# ROC CURVE
# -----------------------------
plt.figure()

for name, model in models.items():
    if name == "Logistic Regression":
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=name)

plt.plot([0, 1], [0, 1], linestyle='--')
plt.title("ROC Curve")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.legend()
plt.show()

# -----------------------------
# FEATURE IMPORTANCE
# NOTE: These correspond to encoded features
# -----------------------------
feature_importance = pd.Series(
    best_rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
feature_importance.head(10).plot(kind='bar')
plt.title("Top Features Affecting Churn")
plt.show()

# -----------------------------
# CONFUSION MATRIX (fixed threshold)
# -----------------------------
y_prob = best_rf.predict_proba(X_test)[:, 1]
y_pred = (y_prob > THRESHOLD).astype(int)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =====================================================
# SAVE PIPELINE
# =====================================================

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

X_raw = original_dataset.drop('Churn', axis=1)
y_raw = original_dataset['Churn']

cat_cols = X_raw.select_dtypes(include=['object']).columns
num_cols = X_raw.select_dtypes(exclude=['object']).columns

preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
])

pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', best_rf)
])

# NOTE: Pipeline is trained on original (non-SMOTE) data
pipeline.fit(X_raw, y_raw)

import joblib
joblib.dump(pipeline, 'churn_pipeline.pkl')

print("✅ Pipeline saved successfully!")