import torch

class SegmentationMetrics:
    """Calcule Pixel Accuracy, Mean Accuracy et mIoU via une matrice de confusion globale."""
    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def reset(self):
        self.confusion_matrix.zero_()

    @torch.no_grad()
    def update(self, preds, targets):
        """
        preds   : (B, H, W) tenseur d'entiers (après argmax(dim=1))
        targets : (B, H, W) tenseur d'entiers (masque vérité terrain)
        """
        preds = preds.view(-1).cpu()
        targets = targets.view(-1).cpu()

        # Masquer les pixels à ignorer (255)
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        preds = preds[valid]
        targets = targets[valid]

        # Mise à jour vectorisée de la matrice de confusion
        indices = self.num_classes * targets + preds
        cm = torch.bincount(indices, minlength=self.num_classes ** 2)
        self.confusion_matrix += cm.view(self.num_classes, self.num_classes)

    def compute(self):
        cm = self.confusion_matrix.float()
        diag = torch.diag(cm)
        row_sum = cm.sum(dim=1)  # Vrais positifs + Faux négatifs (Ground Truth)
        col_sum = cm.sum(dim=0)  # Vrais positifs + Faux positifs (Prédictions)

        # IoU par classe = TP / (TP + FP + FN)
        denom = row_sum + col_sum - diag
        iou = torch.where(denom > 0, diag / denom, torch.tensor(float("nan")))
        miou = torch.nanmean(iou).item()

        # Pixel Accuracy globale
        pixel_acc = (diag.sum() / cm.sum().clamp(min=1)).item()

        # Mean Accuracy (rappel moyen par classe)
        acc_cls = torch.where(row_sum > 0, diag / row_sum, torch.tensor(float("nan")))
        mean_acc = torch.nanmean(acc_cls).item()

        return {
            "mIoU": miou,
            "pixel_acc": pixel_acc,
            "mean_acc": mean_acc,
            "iou_per_class": iou.numpy(),
        }