"""
Smart Crop Prediction System - Model Training Script
Course: MMJ44603 Artificial Intelligence for Agriculture
Semester 2, Academic Year 2025/2026

This script trains 5 ML algorithms and saves the best model.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, cohen_kappa_score, confusion_matrix,
    classification_report
)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD & INSPECT DATASET
# ─────────────────────────────────────────────
print("=" * 60)
print("  SMART CROP PREDICTION - MODEL TRAINING")
print("=" * 60)

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'crop_recommendation.csv')
df = pd.read_csv(DATA_PATH)

print(f"\n[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"[INFO] Columns: {list(df.columns)}")
print(f"[INFO] Unique crops: {df['label'].nunique()}")
print(f"[INFO] Missing values: {df.isnull().sum().sum()}")
print(f"[INFO] Duplicates: {df.duplicated().sum()}")

# ─────────────────────────────────────────────
# 2. PRE-PROCESSING
# ─────────────────────────────────────────────
print("\n[STEP] Pre-processing data...")

# Drop duplicates
df.drop_duplicates(inplace=True)
print(f"[INFO] After removing duplicates: {df.shape[0]} rows")

# Features and target
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
TARGET   = 'label'

X = df[FEATURES].values
y_raw = df[TARGET].values

# Label encode target
le = LabelEncoder()
y = le.fit_transform(y_raw)

# Compute dataset stats for dashboard
stats = {}
for feat in FEATURES:
    stats[feat] = {
        'min':  round(float(df[feat].min()), 2),
        'max':  round(float(df[feat].max()), 2),
        'mean': round(float(df[feat].mean()), 2),
        'std':  round(float(df[feat].std()), 2),
    }

crop_counts = df[TARGET].value_counts().to_dict()

# Scale features (for SVM & KNN)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train / test split (80 / 20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train_sc, X_test_sc, _, _ = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)

print(f"[INFO] Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 3. DEFINE MODELS
# ─────────────────────────────────────────────
models = {
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42, max_depth=15),
        "scaled": False
    },
    "Random Forest": {
        "model": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "scaled": False
    },
    "KNN": {
        "model": KNeighborsClassifier(n_neighbors=5),
        "scaled": True
    },
    "SVM": {
        "model": SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        "scaled": True
    },
    "Naive Bayes": {
        "model": GaussianNB(),
        "scaled": False
    },
}

# ─────────────────────────────────────────────
# 4. TRAIN & EVALUATE
# ─────────────────────────────────────────────
print("\n[STEP] Training and evaluating models...\n")

results = {}
best_model_name   = None
best_accuracy     = 0.0
best_trained_model = None

for name, cfg in models.items():
    clf    = cfg["model"]
    use_sc = cfg["scaled"]

    Xtr = X_train_sc if use_sc else X_train
    Xte = X_test_sc  if use_sc else X_test

    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xte)

    acc   = round(accuracy_score(y_test, y_pred) * 100, 2)
    prec  = round(precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    rec   = round(recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    f1    = round(f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    kappa = round(cohen_kappa_score(y_test, y_pred) * 100, 2)

    results[name] = {
        "accuracy":  acc,
        "precision": prec,
        "recall":    rec,
        "f1_score":  f1,
        "kappa":     kappa,
    }

    print(f"  [{name:15s}]  Acc={acc:6.2f}%  Prec={prec:6.2f}%  Rec={rec:6.2f}%  "
          f"F1={f1:6.2f}%  Kappa={kappa:6.2f}%")

    if acc > best_accuracy:
        best_accuracy      = acc
        best_model_name    = name
        best_trained_model = clf

print(f"\n[INFO] Best model: {best_model_name} ({best_accuracy:.2f}%)")

# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────────
rf_model = models["Random Forest"]["model"]
feature_importances = {
    feat: round(float(imp) * 100, 2)
    for feat, imp in zip(FEATURES, rf_model.feature_importances_)
}

# ─────────────────────────────────────────────
# 6. CONFUSION MATRIX for best model
# ─────────────────────────────────────────────
use_sc_best = models[best_model_name]["scaled"]
Xte_best    = X_test_sc if use_sc_best else X_test
y_pred_best = best_trained_model.predict(Xte_best)
cm          = confusion_matrix(y_test, y_pred_best)
cm_list     = cm.tolist()

# ─────────────────────────────────────────────
# 7. SAVE ARTIFACTS
# ─────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Save model bundle (model + scaler + encoder)
bundle = {
    "model":        best_trained_model,
    "scaler":       scaler,
    "label_encoder": le,
    "use_scaled":   models[best_model_name]["scaled"],
    "best_model_name": best_model_name,
    "features":     FEATURES,
}
joblib.dump(bundle, os.path.join(MODEL_DIR, 'crop_model.pkl'))
print(f"\n[SAVED] crop_model.pkl")

# Save all model metrics as JSON (for dashboard)
metadata = {
    "best_model":          best_model_name,
    "best_accuracy":       best_accuracy,
    "model_results":       results,
    "feature_importances": feature_importances,
    "features":            FEATURES,
    "crop_classes":        list(le.classes_),
    "crop_counts":         crop_counts,
    "dataset_stats":       stats,
    "confusion_matrix":    cm_list,
    "num_records":         int(df.shape[0]),
    "num_features":        len(FEATURES),
    "num_classes":         int(le.classes_.shape[0]),
    "train_size":          int(X_train.shape[0]),
    "test_size":           int(X_test.shape[0]),
}
with open(os.path.join(MODEL_DIR, 'metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"[SAVED] metadata.json")

print("\n" + "=" * 60)
print("  TRAINING COMPLETE!")
print("=" * 60)
print(f"\n  Best Model  : {best_model_name}")
print(f"  Accuracy    : {best_accuracy:.2f}%")
print(f"  Kappa       : {results[best_model_name]['kappa']:.2f}%")
print(f"  F1 Score    : {results[best_model_name]['f1_score']:.2f}%")
print("\n  Run:  python app.py\n")
