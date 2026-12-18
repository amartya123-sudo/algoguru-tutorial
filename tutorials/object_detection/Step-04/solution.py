result = results[0]

boxes = result.boxes

print(boxes.xyxy)
print(boxes.conf)
print(boxes.cls)
