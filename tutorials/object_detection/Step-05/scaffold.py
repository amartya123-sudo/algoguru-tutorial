from ultralytics import YOLO
import matplotlib.pyplot as plt

model = YOLO("yolov8n.pt")
results = model("assets/street.jpg")
result = results[0]

{{USER_CODE}}
