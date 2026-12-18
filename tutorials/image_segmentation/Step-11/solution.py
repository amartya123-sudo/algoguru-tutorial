import torch
import numpy as np

model.eval()
sample_img, sample_mask = next(iter(val_loader))
with torch.no_grad():
    pred_logits = model(sample_img[:1])
pred_mask = (torch.sigmoid(pred_logits) > 0.5).float()

input_display = sample_img[0].permute(1, 2, 0).numpy()
gt_display = sample_mask[0, 0].numpy()
pred_display = pred_mask[0, 0].numpy()

print(f"Input display shape: {input_display.shape}")
print(f"GT display shape: {gt_display.shape}")
print(f"Pred display shape: {pred_display.shape}")
print(f"Unique predicted values: {np.unique(pred_display).tolist()}")
