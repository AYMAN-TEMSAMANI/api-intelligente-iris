"""
Entraînement, évaluation et sauvegarde du modèle de classification Iris.
Projet : API Intelligente de Classification Iris (FastAPI • Scikit-learn)
Auteur : Ayman Temsamani — EMSI Tanger (5e année Data Science & IA)
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "iris_model.pkl"
INFO_PATH = BASE_DIR / "model_info.json"

FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
MODEL_VERSION = "1.0.0"


def train_and_save(verbose: bool = True) -> dict:
    """Entraîne, évalue (split stratifié 80/20), réentraîne sur 150 observations et sauvegarde."""
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=FEATURE_NAMES)
    y = iris.target
    target_names = list(iris.target_names)

    if verbose:
        print(f"[INFO] Chargement du jeu de données Iris ({len(X)} observations, {len(FEATURE_NAMES)} caractéristiques)...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    if verbose:
        print(f"[INFO] Découpage stratifié : {len(X_train)} entraînement / {len(X_test)} test (random_state=42)")
        print("[INFO] Entraînement RandomForestClassifier(n_estimators=100, random_state=42)...")

    eval_model = RandomForestClassifier(n_estimators=100, random_state=42)
    eval_model.fit(X_train, y_train)
    y_pred = eval_model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    correct = int((y_pred == y_test).sum())
    errors = int((y_pred != y_test).sum())
    cm = confusion_matrix(y_test, y_pred).tolist()
    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(FEATURE_NAMES, eval_model.feature_importances_)
    }

    # Réentraînement du modèle final sur l'ensemble des 150 observations
    final_model = RandomForestClassifier(n_estimators=100, random_state=42)
    final_model.fit(X, y)
    joblib.dump(final_model, MODEL_PATH)

    model_info = {
        "model_name": "RandomForestClassifier",
        "model_version": MODEL_VERSION,
        "author": "Ayman Temsamani",
        "dataset": "Iris (Scikit-learn)",
        "n_samples_total": int(len(X)),
        "n_train_eval": int(len(X_train)),
        "n_test_eval": int(len(X_test)),
        "hyperparameters": {
            "n_estimators": 100,
            "random_state": 42,
            "test_size": 0.2,
            "stratify": True,
        },
        "evaluation": {
            "accuracy": round(acc, 4),
            "accuracy_percent": round(acc * 100, 2),
            "correct_predictions": correct,
            "errors": errors,
            "confusion_matrix": cm,
        },
        "feature_names": FEATURE_NAMES,
        "feature_importances": importances,
        "classes": target_names,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=4, ensure_ascii=False)

    if verbose:
        print("-" * 60)
        print(f"  Accuracy sur jeu de test  : {acc * 100:.2f}% ({correct} / {len(y_test)} prédictions correctes)")
        print(f"  Erreurs de classification : {errors} (Versicolor <-> Virginica)")
        print(f"  Matrice de confusion      : {cm}")
        imp_str = "  ".join(f"{k}={v * 100:.1f}%" for k, v in sorted(importances.items(), key=lambda item: -item[1]))
        print(f"  Importance des variables  : {imp_str}")
        print("-" * 60)
        print(f"[OK] Modèle final réentraîné sur les {len(X)} observations -> {MODEL_PATH.name}")
        print(f"[OK] Métadonnées exportées -> {INFO_PATH.name}")

    return model_info


if __name__ == "__main__":
    train_and_save(verbose=True)
