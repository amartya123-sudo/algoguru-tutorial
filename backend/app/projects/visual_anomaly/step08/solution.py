from typing import Sequence
import numpy as np
import torch


def calibrate_threshold(
    scores: Sequence[float] | np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
) -> dict[str, float]:
    """Find the anomaly score threshold maximizing F1 on labeled validation patches.

    Args:
        scores: 1D sequence/array/tensor of scalar image anomaly scores.
        labels: 1D binary ground-truth labels (0 = clean, 1 = defective).

    Returns:
        Dictionary with keys: 'threshold', 'precision', 'recall', 'f1', 'accuracy'.
    """
    scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels_arr = np.asarray(labels, dtype=np.int64).reshape(-1)

    if scores_arr.size == 0 or scores_arr.size != labels_arr.size:
        raise ValueError("scores and labels must be non-empty and of equal length.")
    if int((labels_arr == 1).sum()) == 0:
        raise ValueError("labels must contain at least one defective sample (1).")

    unique_scores = np.unique(scores_arr)
    candidates: list[tuple[float, float]] = [(float(unique_scores[0]) - 1e-6, 0.0)]
    for i in range(len(unique_scores) - 1):
        mid = float((unique_scores[i] + unique_scores[i + 1]) / 2.0)
        gap = float(unique_scores[i + 1] - unique_scores[i])
        candidates.append((mid, gap))
    candidates.append((float(unique_scores[-1]) + 1e-6, 0.0))

    best_key = (-1.0, -1.0, -1.0)
    best_result: dict[str, float] = {}

    for thr, gap in candidates:
        preds = (scores_arr >= thr).astype(np.int64)
        tp = int(((preds == 1) & (labels_arr == 1)).sum())
        fp = int(((preds == 1) & (labels_arr == 0)).sum())
        fn = int(((preds == 0) & (labels_arr == 1)).sum())
        tn = int(((preds == 0) & (labels_arr == 0)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / float(labels_arr.size)

        key = (round(f1, 12), round(accuracy, 12), gap)
        if key > best_key:
            best_key = key
            best_result = {
                "threshold": float(thr),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "accuracy": float(accuracy),
            }

    return best_result


if __name__ == "__main__":
    clean_scores = [0.009, 0.011, 0.014, 0.015]
    defect_scores = [0.180, 0.210, 0.295, 0.340]
    metrics = calibrate_threshold(
        clean_scores + defect_scores,
        [0] * len(clean_scores) + [1] * len(defect_scores),
    )
    assert metrics["f1"] == 1.0
    assert 0.015 < metrics["threshold"] < 0.180
    print("Calibrated metrics:", metrics)
