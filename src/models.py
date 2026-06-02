import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CAT_FEATURES = ["card_type", "merchant_category", "terminal_type"]
TARGET_CHANNEL = "channel"
TARGET_MTI     = "mti"
DROP_COLS      = ["transaction_id"]
MODEL_NAMES    = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]


def preprocess(data):
    df = data.drop(columns=DROP_COLS + [TARGET_CHANNEL, TARGET_MTI], errors="ignore")
    df = pd.get_dummies(df, columns=CAT_FEATURES, drop_first=False).astype(float)
    y_channel = data[TARGET_CHANNEL]
    y_mti     = data[TARGET_MTI]
    return df, y_channel, y_mti


def get_classifiers():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree":     DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=42),
        "Random Forest":     RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
    }


def train_classifiers(classifiers, X_train, y_train):
    fitted = {}
    for name, clf in classifiers.items():
        print(f"  Training {name}...")
        clf.fit(X_train, y_train)
        fitted[name] = clf
    return fitted


def save_feature_importance(fitted, feature_names, target_name, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    rf = fitted.get("Random Forest")
    if rf is None:
        return
    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1][:20]
    feats  = [feature_names[i] for i in idx][::-1]
    values = importances[idx][::-1]

    plt.figure(figsize=(9, 6))
    plt.barh(range(len(feats)), values, color="steelblue")
    plt.yticks(range(len(feats)), feats, fontsize=8)
    plt.xlabel("Importance")
    plt.title(f"Top Feature Importances – {target_name} (Random Forest)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"feature_importance_{target_name.lower()}.png"),
                dpi=100, bbox_inches="tight")
    plt.close()
