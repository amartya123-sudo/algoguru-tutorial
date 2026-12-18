import torch

def segment_image(model, image_tensor, threshold=0.5):
    model.eval()
    with torch.no_grad():
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        logits = model(image_tensor)
        probs = torch.sigmoid(logits)
        binary_mask = (probs > threshold).float()
    return binary_mask

test_img = torch.randn(3, 64, 64)
result = segment_image(model, test_img)
result_squeezed = result.squeeze()

print(f"Input shape: {test_img.shape}")
print(f"Output mask shape: {result.shape}")
print(f"Squeezed mask shape: {result_squeezed.shape}")
print(f"Unique values: {torch.unique(result).tolist()}")
print("Segmentation pipeline complete!")
