image_width = 640
image_height = 480
bbox = [100, 50, 300, 250]
class_id = 0

center_x = ((bbox[0] + bbox[2]) / 2) / image_width
center_y = ((bbox[1] + bbox[3]) / 2) / image_height
width = (bbox[2] - bbox[0]) / image_width
height = (bbox[3] - bbox[1]) / image_height

annotation = f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
print(annotation)
