threshold = 0.5

scores = boxes.conf

mask = scores >= threshold

filtered_boxes = boxes[mask]

print(f"Kept {len(filtered_boxes)} of {len(scores)} detections")
