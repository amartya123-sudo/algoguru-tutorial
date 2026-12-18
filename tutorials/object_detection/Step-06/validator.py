def validate(namespace):
    scores = namespace.get("scores")
    mask = namespace.get("mask")
    filtered_boxes = namespace.get("filtered_boxes")

    assert scores is not None, "Extract confidence scores into variable scores."
    assert mask is not None, "Create boolean mask."
    assert filtered_boxes is not None, "Filter boxes using mask into filtered_boxes."
    assert len(filtered_boxes) <= len(scores), "Filtered boxes count should be <= total."

    return "Great job! Filtering by confidence works."
