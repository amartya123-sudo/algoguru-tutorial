from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model("assets/street.jpg")

{{USER_CODE}}
