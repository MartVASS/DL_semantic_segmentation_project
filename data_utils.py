import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.datasets import SBDataset

# Normalisation ImageNet (indispensable avec un backbone VGG-16 pré-entraîné)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_default_img_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class SegmentationDataset(Dataset):
    """Dataset générique pour les paires (image, masque) extraites (NYUDv2, SIFT Flow)."""
    def __init__(self, root, split="train", img_transform=None, img_ext=None, lbl_ext=".png"):
        self.img_dir = os.path.join(root, split, "images")
        self.lbl_dir = os.path.join(root, split, "labels")
        self.img_transform = img_transform or get_default_img_transform()
        self.lbl_ext = lbl_ext

        valid_exts = (img_ext,) if img_ext else (".jpg", ".jpeg", ".png")
        self.files = sorted([
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith(valid_exts)
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        stem = os.path.splitext(fname)[0]

        img_path = os.path.join(self.img_dir, fname)
        lbl_path = os.path.join(self.lbl_dir, stem + self.lbl_ext)

        img = Image.open(img_path).convert("RGB")
        lbl = Image.open(lbl_path)

        if self.img_transform:
            img = self.img_transform(img)

        # Pas de ToTensor() sur le masque pour éviter la division par 255
        lbl = torch.as_tensor(np.array(lbl), dtype=torch.long)
        return img, lbl


class VOC2011Dataset(Dataset):
    """Dataset PASCAL VOC 2011 Segmentation."""
    def __init__(self, root="/content/data/TrainVal/VOCdevkit/VOC2011",
                 split="train", img_transform=None, target_size=None):
        self.img_dir = os.path.join(root, "JPEGImages")
        self.lbl_dir = os.path.join(root, "SegmentationClass")
        self.img_transform = img_transform or get_default_img_transform()
        self.target_size = target_size  # tuple (H, W) ex: (256, 256) pour batch_size > 1

        split_file = os.path.join(root, "ImageSets", "Segmentation", f"{split}.txt")
        with open(split_file, "r") as f:
            self.ids = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img = Image.open(os.path.join(self.img_dir, f"{img_id}.jpg")).convert("RGB")
        lbl = Image.open(os.path.join(self.lbl_dir, f"{img_id}.png"))

        if self.target_size is not None:
            # Bilinéaire pour l'image, NEAREST obligatoire pour le masque (ne pas interpoler les classes !)
            h, w = self.target_size
            img = img.resize((w, h), Image.BILINEAR)
            lbl = lbl.resize((w, h), Image.NEAREST)

        if self.img_transform:
            img = self.img_transform(img)

        lbl = torch.as_tensor(np.array(lbl), dtype=torch.long)
        return img, lbl


def get_dataloaders(name, batch_size=4, num_workers=2, voc_size=(256, 256)):
    """Retourne (train_loader, val_loader, num_classes) pour le dataset demandé."""
    name = name.lower()

    if name == "voc2011":
        root = "/content/data/TrainVal/VOCdevkit/VOC2011"
        train_ds = VOC2011Dataset(root, split="train", target_size=voc_size)
        val_ds = VOC2011Dataset(root, split="val", target_size=voc_size)
        num_classes = 21

    elif name == "voc_sbd":
        # Transformations alignées sur voc_size (H, W) et normalisation ImageNet
        img_tf = transforms.Compose([
            transforms.Resize(voc_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        def mask_tf(mask):
            h, w = voc_size
            mask = mask.resize((w, h), resample=Image.NEAREST)
            return torch.as_tensor(np.array(mask), dtype=torch.long)

        # Entraînement : 8 498 images de SBD (téléchargé en local sur Colab)
        train_ds = SBDataset(
            root="/content/data/sbd",
            image_set="train",
            mode="segmentation",
            download=True,
            transform=img_tf,
            target_transform=mask_tf,
        )

        # Validation : VOC 2011 val (pour comparer directement avec tes scores précédents)
        voc_root = "/content/data/TrainVal/VOCdevkit/VOC2011"
        val_ds = VOC2011Dataset(voc_root, split="val", target_size=voc_size)
        num_classes = 21

    elif name == "nyud":
        root = "/content/data/nyud"
        train_ds = SegmentationDataset(root, split="train")
        val_ds = SegmentationDataset(root, split="val")
        num_classes = 40

    elif name == "siftflow":
        root = "/content/data/siftflow"
        train_ds = SegmentationDataset(root, split="train")
        val_ds = SegmentationDataset(root, split="val")
        num_classes = 33

    else:
        raise ValueError(
            f"Dataset inconnu : {name}. Choisir parmi 'voc2011', 'voc_sbd', 'nyud', 'siftflow'."
        )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, num_classes