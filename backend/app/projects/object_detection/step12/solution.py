from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt
from collections import Counter

model = YOLO("yolov8n.pt")
results = model("assets/street.jpg")
result = results[0]

scores = result.boxes.conf
mask = scores >= 0.5
filtered_boxes = result.boxes[mask]

class_ids = filtered_boxes.cls.tolist()
class_names_list = [model.names[int(cls)] for cls in class_ids]
counts = Counter(class_names_list)

def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    if union == 0:
        return 0.0
    return intersection / union

annotated = result.plot()
plt.imshow(annotated)
plt.axis("off")
plt.show()

print(counts)
print("Pipeline complete!")
