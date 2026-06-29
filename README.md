# 🌸 Iris Flower Classification

A complete machine learning pipeline on the classic Iris dataset — featuring exploratory data analysis, two classifier models, confusion matrix evaluation, and an interactive CLI predictor.

---

## 📁 Project Structure

```
iris-flower-classification/
│
├── iris_classification.py   # EDA, model training, evaluation & plots
├── iris_predict.py          # CLI tool to predict species for new input
├── README.md
│
└── outputs/                 # Generated figures (after running the script)
    ├── eda.png              # Histograms, box plots, scatter pairs
    ├── pairplot.png         # Feature pair plot with KDE
    ├── stats.png            # Descriptive statistics table
    └── results.png          # Accuracy comparison, confusion matrices, decision tree
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install scikit-learn matplotlib seaborn pandas numpy
```

### Run the full pipeline

```bash
python iris_classification.py
```

This will print model metrics to the terminal and save all 4 figures to your working directory.

---

## 🖥️ CLI Predictor

Predict the species of a flower from your own measurements.

**Interactive mode** (guided prompts):
```bash
python iris_predict.py
```

**Inline mode** (sepal_length sepal_width petal_length petal_width):
```bash
python iris_predict.py 5.1 3.5 1.4 0.2
```

**Switch models** (default is Logistic Regression):
```bash
python iris_predict.py 6.3 3.3 6.0 2.5 --model dt
```

---

## 📊 Dataset

The [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-plants-dataset) contains **150 samples** across **3 species** (50 each):

| Species | Sepal Length | Sepal Width | Petal Length | Petal Width |
|---|---|---|---|---|
| Setosa | 5.01 ± 0.35 | 3.42 ± 0.38 | 1.46 ± 0.17 | 0.24 ± 0.11 |
| Versicolor | 5.94 ± 0.52 | 2.77 ± 0.31 | 4.26 ± 0.47 | 1.33 ± 0.20 |
| Virginica | 6.59 ± 0.64 | 2.97 ± 0.32 | 5.55 ± 0.55 | 2.03 ± 0.27 |

---

## 🤖 Models & Results

Both models were trained on 75% of the data (stratified split) and evaluated on the remaining 25%.

| Model | Test Accuracy | CV Accuracy (5-fold) |
|---|---|---|
| Logistic Regression | 92.1% | 96.0% |
| Decision Tree (max_depth=4) | 92.1% | 95.3% |

### Key Findings

- **Setosa** is perfectly classified by both models — its petal dimensions are completely distinct from the other two species.
- **Versicolor and Virginica** have overlapping features, leading to 3 misclassifications (out of 38 test samples) in both models.
- **Petal length and petal width** are the most discriminative features — a single split at petal width ≤ 0.75 cm isolates Setosa entirely.
- Logistic Regression has a slightly higher cross-validation accuracy, suggesting marginally better generalization.

---

## 📈 Visualizations

| Figure | Description |
|---|---|
| `eda.png` | Histograms, box plots, and scatter pairs for all 4 features |
| `pairplot.png` | All 6 feature combinations with KDE density on the diagonal |
| `stats.png` | Mean ± std per species per feature |
| `results.png` | Accuracy bar chart, confusion matrices, and decision tree structure |

---

## 🛠️ Tech Stack

- **Python 3.x**
- `scikit-learn` — models, metrics, preprocessing
- `matplotlib` + `seaborn` — visualizations
- `pandas` + `numpy` — data handling
