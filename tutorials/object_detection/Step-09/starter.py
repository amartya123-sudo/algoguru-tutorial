def calculate_iou(box_a, box_b):
    # Format: [x1, y1, x2, y2]
    # TODO: Calculate intersection coordinates
    # TODO: Calculate intersection area
    # TODO: Calculate union area
    # TODO: Return IoU ratio (intersection / union)
    pass


box_a = [100, 100, 300, 300]
box_b = [150, 150, 350, 350]

iou = calculate_iou(box_a, box_b)
print(f"IoU: {iou:.4f}")
