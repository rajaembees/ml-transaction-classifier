import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, confusion_matrix)

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]


def _row(model, X, y):
    pred = model.predict(X)
    return {
        "Accuracy":            accuracy_score(y, pred),
        "F1 (weighted)":       f1_score(y, pred, average="weighted", zero_division=0),
        "Precision (weighted)":precision_score(y, pred, average="weighted", zero_division=0),
        "Recall (weighted)":   recall_score(y, pred, average="weighted", zero_division=0),
    }


def evaluate_all(fitted, X_train, y_train, X_test, y_test,
                 target_name, output_dir="outputs", plot_dir="outputs/plots"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    train_rows = [_row(fitted[n], X_train, y_train) for n in MODEL_NAMES]
    test_rows  = [_row(fitted[n], X_test,  y_test)  for n in MODEL_NAMES]

    train_df = pd.DataFrame(train_rows, index=MODEL_NAMES)
    test_df  = pd.DataFrame(test_rows,  index=MODEL_NAMES)

    train_df.to_csv(os.path.join(output_dir, f"{target_name.lower()}_train_perf.csv"))
    test_df.to_csv( os.path.join(output_dir, f"{target_name.lower()}_test_perf.csv"))

    best_name  = test_df["Accuracy"].idxmax()
    best_model = fitted[best_name]
    _save_confusion_matrix(best_model, X_test, y_test, best_name, target_name, plot_dir)
    _save_comparison_chart(test_df, target_name, plot_dir)

    print(f"\n--- {target_name} Classification – Test Performance ---")
    print(test_df.to_string(float_format="%.4f"))
    print(f"Best: {best_name}  (Acc={test_df.loc[best_name,'Accuracy']:.4f})")

    return train_df, test_df


def _save_confusion_matrix(model, X_test, y_test, model_name, target_name, plot_dir):
    pred    = model.predict(X_test)
    classes = sorted(y_test.unique())
    cm      = confusion_matrix(y_test, pred, labels=classes)
    cm_pct  = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(max(6, len(classes)), max(5, len(classes)-1)))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                linewidths=0.5, cbar_kws={"label":"% of True Class"}, ax=ax)
    ax.set_title(f"Confusion Matrix – {target_name}\n({model_name})", fontsize=11)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{target_name.lower()}_confusion_matrix.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def _save_comparison_chart(test_df, target_name, plot_dir):
    metrics = ["Accuracy", "F1 (weighted)", "Precision (weighted)", "Recall (weighted)"]
    colors  = ["steelblue", "darkorange", "seagreen", "tomato"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    for ax, metric in zip(axes, metrics):
        bars = ax.bar(range(len(MODEL_NAMES)), test_df[metric], color=colors)
        ax.set_xticks(range(len(MODEL_NAMES)))
        ax.set_xticklabels([f"M{i+1}" for i in range(len(MODEL_NAMES))])
        ax.set_title(metric, fontsize=9); ax.set_ylim(0, 1.1)
        for bar, val in zip(bars, test_df[metric]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    patches = [plt.Rectangle((0,0),1,1,color=c) for c in colors]
    fig.legend(patches, [f"M{i+1}: {n}" for i,n in enumerate(MODEL_NAMES)],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5,-0.15), fontsize=8)
    plt.suptitle(f"{target_name} – Model Comparison (Test Set)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{target_name.lower()}_model_comparison.png"),
                dpi=100, bbox_inches="tight")
    plt.close()
