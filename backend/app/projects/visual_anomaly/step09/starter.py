from collections import deque
import numpy as np
import torch


def extract_defect_boxes(
    anomaly_map: torch.Tensor | np.ndarray,
    threshold: float,
    min_area: int = 4,
) -> list[tuple[int, int, int, int, float]]:
    """Extract (x1, y1, x2, y2, peak_score) boxes from connected components above threshold.

    Args:
        anomaly_map: 2D (H, W) heatmap tensor or NumPy array (or (1, H, W)).
        threshold: Minimum pixel anomaly value included in foreground components.
        min_area: Minimum pixel area required to keep a connected component.

    Returns:
        List of (x1, y1, x2, y2, peak_score) tuples sorted descending by peak_score,
        where (x1, y1) is inclusive top-left and (x2, y2) is exclusive bottom-right.
    """
    # TODO: Threshold anomaly_map >= threshold into a 2D boolean foreground mask,
    # run 8-connected BFS flood-fill using collections.deque (no cv2),
    # discard components smaller than min_area, compute bounding box (x1, y1, x2, y2)
    # and peak_score per component, and return sorted descending by peak_score.
    raise NotImplementedError("Implement extract_defect_boxes")


if __name__ == "__main__":
    sample_map = torch.zeros((32, 32), dtype=torch.float32)
    sample_map[6:11, 8:14] = 0.85
    sample_map[20:24, 21:26] = 0.62
    sample_map[2, 2] = 0.90  # 1-pixel noise speckle (< min_area)
    boxes = extract_defect_boxes(sample_map, threshold=0.30, min_area=4)
    print("Extracted boxes:", boxes)
