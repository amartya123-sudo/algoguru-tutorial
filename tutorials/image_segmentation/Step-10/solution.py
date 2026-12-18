import torch

def compute_iou(pred, target, threshold=0.5):
    pred_binary = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.item()

model.eval()
total_iou = 0.0
num_batches = 0

with torch.no_grad():
    for images, masks in val_loader:
        outputs = model(images)
        total_iou += compute_iou(outputs, masks)
        num_batches += 1

mean_iou = total_iou / num_batches
print(f"Mean IoU on validation set: {mean_iou:.4f}")
