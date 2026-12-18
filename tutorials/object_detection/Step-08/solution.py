from collections import Counter

results = model("assets/street.jpg")
result = results[0]

class_ids = result.boxes.cls.tolist()
class_names_list = [model.names[int(cls)] for cls in class_ids]
counts = Counter(class_names_list)

print(counts)
