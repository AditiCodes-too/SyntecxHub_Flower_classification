"""
Iris Flower Classification
==========================
EDA + Logistic Regression vs Decision Tree + Confusion Matrix
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── Palette ──────────────────────────────────────────────────────────────────
COLORS = ["#4C72B0", "#DD8452", "#55A868"]   # blue / orange / green
SPECIES = ["Setosa", "Versicolor", "Virginica"]
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
})

# ═══════════════════════════════════════════════════════════════════════════
# 1.  LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, SPECIES)
    return df, iris

# ═══════════════════════════════════════════════════════════════════════════
# 2.  EDA  ── Figure 1
# ═══════════════════════════════════════════════════════════════════════════
def plot_eda(df):
    fig = plt.figure(figsize=(16, 14))
    fig.suptitle("Iris Dataset — Exploratory Data Analysis", fontsize=17, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

    features = df.columns[:4]
    palette  = dict(zip(SPECIES, COLORS))

    # ── Row 0: distribution per feature ──
    for i, feat in enumerate(features):
        ax = fig.add_subplot(gs[0, i])
        for sp, col in palette.items():
            data = df[df["species"] == sp][feat]
            ax.hist(data, bins=15, alpha=0.65, color=col, label=sp, edgecolor="white", linewidth=0.4)
        ax.set_title(feat.replace(" (cm)", ""), fontsize=9, fontweight="bold")
        ax.set_xlabel("cm", fontsize=8)
        if i == 0:
            ax.legend(fontsize=7)

    # ── Row 1: box plots ──
    for i, feat in enumerate(features):
        ax = fig.add_subplot(gs[1, i])
        data_by_sp = [df[df["species"] == sp][feat].values for sp in SPECIES]
        bp = ax.boxplot(data_by_sp, patch_artist=True, widths=0.5,
                        medianprops=dict(color="white", linewidth=2))
        for patch, col in zip(bp["boxes"], COLORS):
            patch.set_facecolor(col)
            patch.set_alpha(0.8)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Set.", "Ver.", "Vir."], fontsize=8)
        ax.set_title(feat.replace(" (cm)", ""), fontsize=9, fontweight="bold")

    # ── Row 2: scatter pair (petal length vs petal width  +  sepal) ──
    pairs = [("petal length (cm)", "petal width (cm)"),
             ("sepal length (cm)", "sepal width (cm)"),
             ("sepal length (cm)", "petal length (cm)"),
             ("petal length (cm)", "sepal width (cm)")]
    for i, (fx, fy) in enumerate(pairs):
        ax = fig.add_subplot(gs[2, i])
        for sp, col in palette.items():
            sub = df[df["species"] == sp]
            ax.scatter(sub[fx], sub[fy], c=col, alpha=0.7, s=22, label=sp, edgecolors="white", linewidth=0.3)
        ax.set_xlabel(fx.replace(" (cm)", ""), fontsize=8)
        ax.set_ylabel(fy.replace(" (cm)", ""), fontsize=8)
        if i == 0:
            ax.legend(fontsize=7)

    fig.savefig("eda.png", bbox_inches="tight")
    plt.close(fig)
    print("✅  EDA figure saved → eda.png")

# ═══════════════════════════════════════════════════════════════════════════
# 3.  PAIR PLOT  ── Figure 2
# ═══════════════════════════════════════════════════════════════════════════
def plot_pairplot(df):
    g = sns.pairplot(
        df, hue="species", palette=dict(zip(SPECIES, COLORS)),
        diag_kind="kde", plot_kws=dict(alpha=0.65, edgecolor="none", s=30),
        diag_kws=dict(linewidth=1.5)
    )
    g.fig.suptitle("Feature-Pair Plot — Iris Dataset", y=1.01, fontsize=14, fontweight="bold")
    g.fig.savefig("pairplot.png", bbox_inches="tight", dpi=130)
    plt.close(g.fig)
    print("✅  Pair-plot saved → pairplot.png")

# ═══════════════════════════════════════════════════════════════════════════
# 4.  TRAIN CLASSIFIERS
# ═══════════════════════════════════════════════════════════════════════════
def train_models(df, iris):
    X = iris.data
    y = iris.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )

    # ── Logistic Regression ──
    lr = LogisticRegression(max_iter=300, random_state=42)
    lr.fit(X_train, y_train)
    lr_pred  = lr.predict(X_test)
    lr_acc   = accuracy_score(y_test, lr_pred)
    lr_cv    = cross_val_score(lr, X_scaled, y, cv=5).mean()

    # ── Decision Tree ──
    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    dt_pred  = dt.predict(X_test)
    dt_acc   = accuracy_score(y_test, dt_pred)
    dt_cv    = cross_val_score(dt, X_scaled, y, cv=5).mean()

    print(f"\n{'─'*45}")
    print(f"  {'Model':<22} {'Test Acc':>8}  {'CV Acc (5-fold)':>15}")
    print(f"{'─'*45}")
    print(f"  {'Logistic Regression':<22} {lr_acc:>8.3f}  {lr_cv:>15.3f}")
    print(f"  {'Decision Tree':<22} {dt_acc:>8.3f}  {dt_cv:>15.3f}")
    print(f"{'─'*45}\n")

    print("── Logistic Regression Report ──")
    print(classification_report(y_test, lr_pred, target_names=SPECIES))
    print("── Decision Tree Report ──")
    print(classification_report(y_test, dt_pred, target_names=SPECIES))

    return {
        "lr": lr, "dt": dt, "scaler": scaler,
        "X_test": X_test, "y_test": y_test,
        "lr_pred": lr_pred, "dt_pred": dt_pred,
        "lr_acc": lr_acc, "dt_acc": dt_acc,
        "lr_cv": lr_cv, "dt_cv": dt_cv,
        "X_train": X_train, "y_train": y_train,
    }

# ═══════════════════════════════════════════════════════════════════════════
# 5.  COMPARISON + CONFUSION MATRICES  ── Figure 3
# ═══════════════════════════════════════════════════════════════════════════
def plot_results(results):
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Model Comparison & Confusion Matrices", fontsize=16, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

    # ── Accuracy bar ──
    ax0 = fig.add_subplot(gs[0, 0])
    models  = ["Logistic\nRegression", "Decision\nTree"]
    test_acc = [results["lr_acc"], results["dt_acc"]]
    cv_acc   = [results["lr_cv"],  results["dt_cv"]]
    x = np.arange(2)
    bars1 = ax0.bar(x - 0.2, test_acc, width=0.35, color=COLORS[0], label="Test", alpha=0.85)
    bars2 = ax0.bar(x + 0.2, cv_acc,   width=0.35, color=COLORS[1], label="CV 5-fold", alpha=0.85)
    ax0.set_xticks(x); ax0.set_xticklabels(models)
    ax0.set_ylim(0.85, 1.02)
    ax0.set_ylabel("Accuracy")
    ax0.set_title("Accuracy Comparison", fontweight="bold")
    ax0.legend(fontsize=9)
    for bar in bars1: ax0.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                               f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2: ax0.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                               f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)

    # ── LR confusion matrix ──
    ax1 = fig.add_subplot(gs[0, 1])
    cm_lr = confusion_matrix(results["y_test"], results["lr_pred"])
    ConfusionMatrixDisplay(cm_lr, display_labels=SPECIES).plot(ax=ax1, colorbar=False, cmap="Blues")
    ax1.set_title("Logistic Regression\nConfusion Matrix", fontweight="bold")
    ax1.set_xticklabels(["Set.", "Ver.", "Vir."], fontsize=9)
    ax1.set_yticklabels(["Set.", "Ver.", "Vir."], fontsize=9)

    # ── DT confusion matrix ──
    ax2 = fig.add_subplot(gs[0, 2])
    cm_dt = confusion_matrix(results["y_test"], results["dt_pred"])
    ConfusionMatrixDisplay(cm_dt, display_labels=SPECIES).plot(ax=ax2, colorbar=False, cmap="Oranges")
    ax2.set_title("Decision Tree\nConfusion Matrix", fontweight="bold")
    ax2.set_xticklabels(["Set.", "Ver.", "Vir."], fontsize=9)
    ax2.set_yticklabels(["Set.", "Ver.", "Vir."], fontsize=9)

    # ── Decision Tree visualisation ──
    ax3 = fig.add_subplot(gs[1, :])
    plot_tree(
        results["dt"],
        feature_names=["sepal length", "sepal width", "petal length", "petal width"],
        class_names=SPECIES,
        filled=True, rounded=True, fontsize=8, ax=ax3,
        impurity=False, precision=2
    )
    ax3.set_title("Decision Tree Structure (max_depth=4)", fontweight="bold")

    fig.savefig("results.png", bbox_inches="tight")
    plt.close(fig)
    print("✅  Results figure saved → results.png")

    # ── Interpretation ──
    print("\n── Confusion Matrix Interpretation ──")
    for name, cm in [("Logistic Regression", cm_lr), ("Decision Tree", cm_dt)]:
        errors = [(SPECIES[i], SPECIES[j], cm[i, j])
                  for i in range(3) for j in range(3) if i != j and cm[i, j] > 0]
        print(f"  {name}:")
        if errors:
            for true, pred, n in errors:
                print(f"    {n} {true} sample(s) misclassified as {pred}")
        else:
            print("    No misclassifications on test set!")

# ═══════════════════════════════════════════════════════════════════════════
# 6.  SUMMARY STATS TABLE  ── Figure 4
# ═══════════════════════════════════════════════════════════════════════════
def plot_stats_summary(df):
    summary = df.groupby("species")[df.columns[:4]].agg(["mean", "std"]).round(2)
    fig, ax = plt.subplots(figsize=(13, 3))
    ax.axis("off")
    cols = [f"{c[0].replace(' (cm)','')}\n({c[1]})" for c in summary.columns]
    rows = summary.index.tolist()
    cell_colours = []
    for i, sp in enumerate(rows):
        row_c = []
        for _ in cols:
            base = COLORS[i]
            row_c.append(base + "30")   # hex alpha trick
        cell_colours.append(row_c)
    tbl = ax.table(
        cellText=summary.values, rowLabels=rows, colLabels=cols,
        cellColours=cell_colours,
        rowColours=[c + "70" for c in COLORS],
        loc="center", cellLoc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)
    ax.set_title("Descriptive Statistics by Species", fontsize=13, fontweight="bold", pad=12)
    fig.savefig("stats.png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    print("✅  Stats table saved → stats.png")

# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df, iris = load_data()
    print(f"Dataset: {df.shape[0]} samples × {df.shape[1]-1} features\n")
    print(df.groupby("species").size().to_string(), "\n")

    plot_eda(df)
    plot_pairplot(df)
    plot_stats_summary(df)
    results = train_models(df, iris)
    plot_results(results)

    print("\n✅  All done! Files in iris_project/")
