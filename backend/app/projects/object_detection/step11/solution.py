from ultralytics import YOLO

model = YOLO("yolov8n.pt")

train_results = model.train(
    data="assets/custom_dataset/data.yaml",
    epochs=1,
    imgsz=640,
)

print("Training complete!")
