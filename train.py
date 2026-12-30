import os
import time
import torch
import torch.nn as nn
from data_utils import get_dataloaders
from metrics import SegmentationMetrics


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, num_classes, device, ignore_index=255):
    model.eval()
    running_loss = 0.0
    metrics = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)

    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, masks)

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        metrics.update(preds, masks)

    res = metrics.compute()
    res["loss"] = running_loss / len(loader.dataset)
    return res


def run_training(
    model,
    dataset_name="voc2011",
    epochs=20,
    batch_size=20,
    lr=1e-3,
    momentum=0.9,
    weight_decay=5e-4,
    save_path="/content/drive/MyDrive/fcn_checkpoints/fcn_alexnet_voc_best.pth",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_loader, val_loader, num_classes = get_dataloaders(dataset_name, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_miou = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_res = evaluate(model, val_loader, criterion, num_classes, device)
        dt = time.time() - t0

        print(
            f"Epoch [{epoch:02d}/{epochs}] ({dt:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_res['loss']:.4f} | "
            f"mIoU: {val_res['mIoU']*100:.2f}% | "
            f"Pixel Acc: {val_res['pixel_acc']*100:.2f}%"
        )

        if val_res["mIoU"] > best_miou:
            best_miou = val_res["mIoU"]
            torch.save(model.state_dict(), save_path)
            print(f"  -> Nouveau meilleur modèle sauvegardé (mIoU: {best_miou*100:.2f}%)")

    print(f"\nEntraînement terminé. Meilleure mIoU : {best_miou*100:.2f}%")
    return best_miou