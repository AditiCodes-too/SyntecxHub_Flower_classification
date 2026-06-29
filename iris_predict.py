#!/usr/bin/env python3
"""
iris_predict.py — CLI predictor for Iris flower species
Usage:
    python iris_predict.py                          # interactive prompt
    python iris_predict.py 5.1 3.5 1.4 0.2        # inline args
    python iris_predict.py --model dt              # use decision tree (default: lr)
"""

import sys
import argparse
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler

SPECIES = ["Setosa 🌸", "Versicolor 🌺", "Virginica 🌷"]
FEATURES = [
    ("Sepal Length", "cm", 4.0, 8.0),
    ("Sepal Width",  "cm", 2.0, 5.0),
    ("Petal Length", "cm", 1.0, 7.0),
    ("Petal Width",  "cm", 0.1, 2.6),
]

# ── Train on full dataset ─────────────────────────────────────────────────
def build_models():
    iris = load_iris()
    X, y = iris.data, iris.target
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    lr = LogisticRegression(max_iter=300, random_state=42)
    lr.fit(X_s, y)

    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X_s, y)

    return scaler, lr, dt

# ── Pretty banner ─────────────────────────────────────────────────────────
def banner():
    print()
    print("╔══════════════════════════════════════════╗")
    print("║   🌸  Iris Flower Species Predictor  🌷  ║")
    print("╚══════════════════════════════════════════╝")
    print()

# ── Predict & display ─────────────────────────────────────────────────────
def predict(measurements, scaler, model, model_name):
    arr = np.array(measurements, dtype=float).reshape(1, -1)
    arr_s = scaler.transform(arr)
    pred  = model.predict(arr_s)[0]
    proba = model.predict_proba(arr_s)[0]

    print()
    print(f"  Model       : {model_name}")
    print(f"  Measurements: sepal {measurements[0]}×{measurements[1]} cm  |  "
          f"petal {measurements[2]}×{measurements[3]} cm")
    print()
    print("  ── Probabilities ──────────────────────")
    for sp, p in zip(SPECIES, proba):
        bar = "█" * int(p * 30)
        print(f"  {sp:<20} {p:5.1%}  {bar}")
    print()
    print(f"  ➜  Predicted Species : {SPECIES[pred]}")
    print()

# ── Interactive mode ──────────────────────────────────────────────────────
def interactive(scaler, model, model_name):
    banner()
    print("  Enter flower measurements (press Ctrl-C to quit)\n")
    while True:
        try:
            vals = []
            for name, unit, lo, hi in FEATURES:
                while True:
                    raw = input(f"  {name} ({unit}, {lo}–{hi}): ").strip()
                    try:
                        v = float(raw)
                        if not (lo <= v <= hi):
                            print(f"    ⚠  Please enter a value between {lo} and {hi}.")
                            continue
                        vals.append(v)
                        break
                    except ValueError:
                        print("    ⚠  Please enter a numeric value.")
            predict(vals, scaler, model, model_name)
            again = input("  Predict another? [Y/n]: ").strip().lower()
            if again in ("n", "no"):
                print("\n  Goodbye! 🌿\n")
                break
            print()
        except KeyboardInterrupt:
            print("\n\n  Goodbye! 🌿\n")
            break

# ── Entry point ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Predict Iris species from sepal/petal measurements.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("measurements", nargs="*", type=float,
                        metavar="MEASUREMENT",
                        help="4 values: sepal_length sepal_width petal_length petal_width")
    parser.add_argument("--model", choices=["lr", "dt"], default="lr",
                        help="lr = Logistic Regression (default), dt = Decision Tree")
    args = parser.parse_args()

    scaler, lr, dt = build_models()
    model      = lr if args.model == "lr" else dt
    model_name = "Logistic Regression" if args.model == "lr" else "Decision Tree"

    if args.measurements:
        if len(args.measurements) != 4:
            print("❌  Please provide exactly 4 measurements: SL SW PL PW")
            sys.exit(1)
        banner()
        predict(args.measurements, scaler, model, model_name)
    else:
        interactive(scaler, model, model_name)

if __name__ == "__main__":
    main()
