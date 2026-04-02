import os
import torch

from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

CLASSES = [
    "Non_Demented",
    "Very_Mild_Demented",
    "Mild_Demented",
    "Moderate_Demented"
]

# ============================
# TRANSFORMACIONES
# ============================

def get_transforms():

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),

        # Aumentos importantes
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_tf, val_test_tf


# ============================
# DATASET CHECK
# ============================

def check_dataset_structure(dataset_dir):

    required = ["train", "val", "test"]

    for folder in required:

        path = os.path.join(dataset_dir, folder)

        if not os.path.exists(path):
            raise FileNotFoundError(f"No existe carpeta: {path}")

        for cls in CLASSES:

            cls_path = os.path.join(path, cls)

            if not os.path.exists(cls_path):
                raise FileNotFoundError(
                    f"Falta clase {cls} en {folder}"
                )


# ============================
# DATALOADERS
# ============================

def get_dataloaders(
    dataset_dir,
    batch_size=32,
    num_workers=4,
    pin_memory=True
):

    print("📂 Cargando dataset desde:", dataset_dir)

    check_dataset_structure(dataset_dir)

    train_tf, val_test_tf = get_transforms()

    train_path = os.path.join(dataset_dir, "train")
    val_path = os.path.join(dataset_dir, "val")
    test_path = os.path.join(dataset_dir, "test")

    # ============================
    # DATASETS
    # ============================

    train_dataset = ImageFolder(
        root=train_path,
        transform=train_tf
    )

    val_dataset = ImageFolder(
        root=val_path,
        transform=val_test_tf
    )

    test_dataset = ImageFolder(
        root=test_path,
        transform=val_test_tf
    )

    print("📊 Clases detectadas:")
    print(train_dataset.classes)

    # ============================
    # DATALOADERS
    # ============================

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    print("✅ Dataloaders creados correctamente")

    return train_loader, val_loader, test_loader