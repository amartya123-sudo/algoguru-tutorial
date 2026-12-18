from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model("assets/street.jpg")
boxes = results[0].boxes

{{USER_CODE}}
