def validate(namespace):
    calculate_iou = namespace.get("calculate_iou")
    iou = namespace.get("iou")

    assert calculate_iou is not None, "Define a function named calculate_iou."
    assert callable(calculate_iou), "calculate_iou must be a function."
    assert iou is not None, "Compute iou using calculate_iou."
    assert isinstance(iou, float), "iou must be a float."
    assert 0.0 <= iou <= 1.0, "iou must be between 0.0 and 1.0."

    expected = 22500 / 57500
    test_iou = calculate_iou([100, 100, 300, 300], [150, 150, 350, 350])
    assert abs(test_iou - expected) < 0.01, f"calculate_iou returned {test_iou:.4f}, expected {expected:.4f}."
    assert abs(calculate_iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 0.001, "Identical boxes should have IoU = 1.0."
    assert calculate_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0, "Disjoint boxes should have IoU = 0.0."

    return "Great! IoU correctly calculated."
