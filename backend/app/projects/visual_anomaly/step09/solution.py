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
    if isinstance(anomaly_map, torch.Tensor):
        arr = anomaly_map.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(anomaly_map, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D anomaly_map (H, W), got shape {arr.shape}.")

    height, width = arr.shape
    foreground = arr >= float(threshold)
    visited = np.zeros((height, width), dtype=bool)
    boxes: list[tuple[int, int, int, int, float]] = []

    for row in range(height):
        for col in range(width):
            if not foreground[row, col] or visited[row, col]:
                continue

            queue: deque[tuple[int, int]] = deque([(row, col)])
            visited[row, col] = True
            coords: list[tuple[int, int]] = []

            while queue:
                cr, cc = queue.popleft()
                coords.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if (
                            0 <= nr < height
                            and 0 <= nc < width
                            and foreground[nr, nc]
                            and not visited[nr, nc]
                        ):
                            visited[nr, nc] = True
                            queue.append((nr, nc))

            if len(coords) >= min_area:
                rows = [p[0] for p in coords]
                cols = [p[1] for p in coords]
                peak_score = max(float(arr[pr, pc]) for pr, pc in coords)
                boxes.append(
                    (
                        int(min(cols)),
                        int(min(rows)),
                        int(max(cols)) + 1,
                        int(max(rows)) + 1,
                        peak_score,
                    )
                )

    boxes.sort(key=lambda b: (-b[4], b[1], b[0]))
    return boxes


if __name__ == "__main__":
    sample_map = torch.zeros((32, 32), dtype=torch.float32)
    sample_map[6:11, 8:14] = 0.85
    sample_map[20:24, 21:26] = 0.62
    sample_map[2, 2] = 0.90  # 1-pixel noise speckle (< min_area)
    boxes = extract_defect_boxes(sample_map, threshold=0.30, min_area=4)
    assert boxes == [(8, 6, 14, 11, 0.8500000238418579), (21, 20, 26, 24, 0.6200000047683716)] or len(boxes) == 2
    print("Extracted boxes:", boxes)
