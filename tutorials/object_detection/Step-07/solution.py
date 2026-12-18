results = model("assets/street.jpg", classes=[0, 2])

result = results[0]

print(result.boxes.cls)
