from torch.utils.data import DataLoader

def validate(namespace):
    train_ds = namespace.get("train_dataset")
    val_ds = namespace.get("val_dataset")
    train_loader = namespace.get("train_loader")
    val_loader = namespace.get("val_loader")
    b_img = namespace.get("batch_images")
    b_mask = namespace.get("batch_masks")

    assert train_ds is not None and len(train_ds) == 160, "train_dataset must have 160 samples (80%)."
    assert val_ds is not None and len(val_ds) == 40, "val_dataset must have 40 samples (20%)."
    assert isinstance(train_loader, DataLoader) and train_loader.batch_size == 8, "train_loader must have batch_size=8."
    assert isinstance(val_loader, DataLoader) and val_loader.batch_size == 8, "val_loader must have batch_size=8."
    assert b_img.shape == (8, 3, 64, 64), f"batch_images shape must be (8, 3, 64, 64), got {b_img.shape}."
    assert b_mask.shape == (8, 1, 64, 64), f"batch_masks shape must be (8, 1, 64, 64), got {b_mask.shape}."
    return "Great! DataLoaders prepared for training."
