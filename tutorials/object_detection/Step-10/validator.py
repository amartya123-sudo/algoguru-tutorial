def validate(namespace):
    center_x = namespace.get("center_x")
    center_y = namespace.get("center_y")
    width = namespace.get("width")
    height = namespace.get("height")
    annotation = namespace.get("annotation")

    assert center_x is not None, "Calculate center_x."
    assert center_y is not None, "Calculate center_y."
    assert width is not None, "Calculate width."
    assert height is not None, "Calculate height."
    assert annotation is not None, "Create variable annotation."

    assert 0.0 <= center_x <= 1.0, "center_x must be normalized between 0 and 1."
    assert 0.0 <= center_y <= 1.0, "center_y must be normalized between 0 and 1."
    assert 0.0 <= width <= 1.0, "width must be normalized between 0 and 1."
    assert 0.0 <= height <= 1.0, "height must be normalized between 0 and 1."

    assert abs(center_x - 0.3125) < 0.001, "center_x should be 0.3125 for given bbox."
    assert abs(center_y - 0.3125) < 0.001, "center_y should be 0.3125 for given bbox."
    assert abs(width - 0.3125) < 0.001, "width should be 0.3125 for given bbox."
    assert abs(height - 0.416667) < 0.001, "height should be 0.4167 for given bbox."

    parts = annotation.strip().split()
    assert len(parts) == 5, "annotation should contain 5 space-separated values."
    assert parts[0] == "0", "class_id should be 0."

    return "Great! YOLO annotation generated correctly."
