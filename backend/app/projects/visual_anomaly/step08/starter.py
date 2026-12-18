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
    # TODO: Convert scores and labels to 1D NumPy arrays, validate non-empty matching lengths
    # and positive samples, sweep midpoint candidate thresholds between sorted unique scores,
    # maximize F1 (breaking ties by accuracy and margin width), and return metrics dict.
    raise NotImplementedError("Implement calibrate_threshold")


if __name__ == "__main__":
    clean_scores = [0.009, 0.011, 0.014, 0.015]
    defect_scores = [0.180, 0.210, 0.295, 0.340]
    metrics = calibrate_threshold(
        clean_scores + defect_scores,
        [0] * len(clean_scores) + [1] * len(defect_scores),
    )
    print("Calibrated metrics:", metrics)
