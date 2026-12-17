"""Evaluation metrics shared by every model in the project."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred, labels=None) -> dict:
    """Accuracy plus macro-averaged precision, recall and F1.

    labels: optional list of class ids to average over. Pass this when y_pred can
    contain invalid ids (e.g. -1 for an unparseable LLM answer) so they count as
    misses but never as an extra class.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def per_class_report(y_true, y_pred, label_names) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support as a DataFrame."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(label_names))),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).T.loc[label_names]