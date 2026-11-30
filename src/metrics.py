"""Метрики качества и сохранение результатов для итогового сравнения."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, recall_score,
                             roc_auc_score)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def classification_metrics(y_true, y_pred, y_proba):
    """ROC-AUC — основная метрика, F1-macro, accuracy и recall по классу «опоздание»."""
    return {
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        "F1-macro": f1_score(y_true, y_pred, average="macro"),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Recall(late)": recall_score(y_true, y_pred, pos_label=1),
    }


def regression_metrics(y_true, y_pred):
    """RMSE — основная метрика, MAE и R²."""
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate_classifier(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    return classification_metrics(y_test, model.predict(X_test), proba)


def evaluate_regressor(model, X_test, y_test):
    return regression_metrics(y_test, model.predict(X_test))


def results_table(rows):
    """rows: {название эксперимента: словарь метрик} → красивая таблица."""
    return pd.DataFrame(rows).T.round(4)


def save_results(lab_name, classification, regression):
    """Сохраняет метрики лабы в results/<lab_name>.json для итогового ноутбука."""
    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {
        "classification": {k: {m: float(v) for m, v in d.items()} for k, d in classification.items()},
        "regression": {k: {m: float(v) for m, v in d.items()} for k, d in regression.items()},
    }
    path = RESULTS_DIR / f"{lab_name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
