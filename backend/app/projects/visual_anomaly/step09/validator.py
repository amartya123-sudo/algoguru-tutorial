import torch


def validate(namespace):
    extract_defect_boxes = namespace.get("extract_defect_boxes")
    assert callable(extract_defect_boxes), "Define a function named 'extract_defect_boxes'."

    try:
        amap = torch.zeros((32, 32), dtype=torch.float32)
        amap[6:11, 8:14] = 0.90   # 5x6 region -> (8, 6, 14, 11)
        amap[20:23, 21:25] = 0.60  # 3x4 region -> (21, 20, 25, 23)
        amap[1, 1:3] = 0.99       # 2-pixel speckle (< min_area=4)

        boxes = extract_defect_boxes(amap, threshold=0.30, min_area=4)
        assert isinstance(boxes, list) and len(boxes) == 2, (
            f"Expected 2 filtered defect boxes (speckle removed), got {len(boxes)}: {boxes}"
        )

        b0, b1 = boxes[0], boxes[1]
        assert len(b0) == 5 and len(b1) == 5, "Each box must be (x1, y1, x2, y2, peak_score)."
        assert b0[:4] == (8, 6, 14, 11) and abs(b0[4] - 0.90) < 1e-4, f"Unexpected primary box {b0}."
        assert b1[:4] == (21, 20, 25, 23) and abs(b1[4] - 0.60) < 1e-4, f"Unexpected secondary box {b1}."

        empty = extract_defect_boxes(torch.full((32, 32), 0.05), threshold=0.30, min_area=4)
        assert empty == [], f"Clean map below threshold must return empty list, got {empty}."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Defect box extraction validation failed: {exc}") from exc

    return "Great! Connected-component defect bounding box extraction verified."
