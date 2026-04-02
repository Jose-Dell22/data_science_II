import argparse
import json
import os
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn

from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cbam import CBAM
from dataset_v2 import get_dataloaders

CLASSES = [
    "Non_Demented",
    "Very_Mild_Demented",
    "Mild_Demented",
    "Moderate_Demented",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_RESULTS = os.path.join(BASE_DIR, "resultados")

DEFAULT_DATASET = os.path.join(BASE_DIR, "dataset_balanceado")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =====================================================
# MODELOS CON DROPOUT DINÁMICO
# =====================================================

class EfficientNetCBAMV2(nn.Module):

    def __init__(self, num_classes=4, dropout=0.4):

        super().__init__()

        base = models.efficientnet_v2_s(
            weights="IMAGENET1K_V1"
        )

        self.features = base.features

        for idx, ch in {4:128,5:160,6:256}.items():

            self.features[idx] = nn.Sequential(
                self.features[idx],
                CBAM(ch)
            )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280,512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512,num_classes)
        )

    def forward(self,x):

        x=self.features(x)

        x=self.pool(x)

        return self.classifier(x)


class MobileNetCBAMV2(nn.Module):

    def __init__(self,num_classes=4,dropout=0.4):

        super().__init__()

        base=models.mobilenet_v3_large(
            weights="IMAGENET1K_V1"
        )

        self.features=base.features

        self.cbam=CBAM(960)

        self.pool=nn.AdaptiveAvgPool2d(1)

        self.classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(960,512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512,num_classes)
        )

    def forward(self,x):

        x=self.features(x)

        x=self.cbam(x)

        x=self.pool(x)

        return self.classifier(x)


class ResNet50CBAMV2(nn.Module):

    def __init__(self,num_classes=4,dropout=0.4):

        super().__init__()

        base=models.resnet50(
            weights="IMAGENET1K_V2"
        )

        self.stem=nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool
        )

        self.layer1=base.layer1
        self.layer2=base.layer2

        self.layer3=nn.Sequential(
            base.layer3,
            CBAM(1024)
        )

        self.layer4=nn.Sequential(
            base.layer4,
            CBAM(2048)
        )

        self.pool=nn.AdaptiveAvgPool2d(1)

        self.classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048,512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512,num_classes)
        )

    def forward(self,x):

        x=self.stem(x)

        x=self.layer1(x)

        x=self.layer2(x)

        x=self.layer3(x)

        x=self.layer4(x)

        x=self.pool(x)

        return self.classifier(x)

class DenseNetCBAMV2(nn.Module):

    def __init__(self, num_classes=4, dropout=0.4):

        super().__init__()

        base = models.densenet121(
            weights="IMAGENET1K_V1"
        )

        self.features = base.features

        self.cbam = CBAM(1024)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.cbam(x)

        x = self.pool(x)

        return self.classifier(x)
# =====================================================
# CONFIGURACIÓN MODELOS
# =====================================================

MODEL_CONFIG = {

    "efficientnet":{
        "model_name":"EfficientNetV2S_CBAM_v2",
        "builder":EfficientNetCBAMV2,
        "epochs_f1":6,
        "epochs_f2":12,
        "patience":7
    },

    "mobilenet":{
        "model_name":"MobileNetV3_CBAM_v2",
        "builder":MobileNetCBAMV2,
        "epochs_f1":10,
        "epochs_f2":18,
        "patience":6
    },

    "resnet":{
        "model_name":"ResNet50_CBAM_v2",
        "builder":ResNet50CBAMV2,
        "epochs_f1":5,
        "epochs_f2":14,
        "patience":5
    },

    "densenet":{
        "model_name":"DenseNet121_CBAM_v2",
        "builder":DenseNetCBAMV2,
        "epochs_f1":7,
        "epochs_f2":16,
        "patience":8
    }

}

# =====================================================
# UTILIDADES
# =====================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    phase="train"
):

    training = optimizer is not None

    model.train() if training else model.eval()

    total_loss=0.0

    total=0

    y_true=[]

    y_pred=[]

    pbar=tqdm(
        loader,
        desc=f"[{phase}]",
        leave=False
    )

    with torch.set_grad_enabled(training):

        for imgs,labels in pbar:

            imgs=imgs.to(DEVICE)

            labels=labels.to(DEVICE)

            outputs=model(imgs)

            loss=criterion(outputs,labels)

            if training:

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

            total_loss+=loss.item()*labels.size(0)

            total+=labels.size(0)

            preds=outputs.argmax(1)

            y_true.extend(labels.cpu().numpy())

            y_pred.extend(preds.cpu().numpy())

    macro_f1=f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    bal_acc=balanced_accuracy_score(
        y_true,
        y_pred
    )

    return (
        total_loss/max(total,1),
        macro_f1,
        bal_acc,
        y_true,
        y_pred
    )

# =====================================================
# ARGUMENTOS CON HIPERPARÁMETROS
# =====================================================

def parse_args():

    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=DEFAULT_DATASET
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.4
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_CONFIG.keys()),
        default=[
            "efficientnet",
            "mobilenet",
            "resnet"
        ]
    )

    return parser.parse_args()

# =====================================================
# DATALOADERS
# =====================================================

def load_dataloaders(
    dataset_dir,
    batch_size
):

    loaders=get_dataloaders(
        dataset_dir,
        batch_size
    )

    if len(loaders)==4:

        train_loader,val_loader,test_loader,_=loaders

    else:

        train_loader,val_loader,test_loader=loaders

    return (
        train_loader,
        val_loader,
        test_loader
    )

# =====================================================
# ENTRENAMIENTO
# =====================================================

def train_one_model(
    model_key,
    train_loader,
    val_loader,
    test_loader,
    args
):

    cfg=MODEL_CONFIG[model_key]

    model=cfg["builder"](
        num_classes=len(CLASSES),
        dropout=args.dropout
    ).to(DEVICE)

    criterion=nn.CrossEntropyLoss()

    optimizer=torch.optim.AdamW(

        model.parameters(),

        lr=args.learning_rate,

        weight_decay=args.weight_decay

    )

    scheduler=ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=3
    )

    best_f1=-1

    wait=0

    for epoch in range(

        cfg["epochs_f1"]+
        cfg["epochs_f2"]

    ):

        run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            "train"
        )

        val_loss,val_f1,_,_,_=run_epoch(
            model,
            val_loader,
            criterion,
            phase="val"
        )

        scheduler.step(val_f1)

        if val_f1>best_f1:

            best_f1=val_f1

            wait=0

        else:

            wait+=1

            if wait>=cfg["patience"]:

                break

    print("Modelo finalizado")

# =====================================================
# MAIN
# =====================================================
def evaluate_model(model, loader, criterion):

    loss, f1, acc, y_true, y_pred = run_epoch(
        model,
        loader,
        criterion,
        phase="test"
    )

    print("\n📊 RESULTADOS EN TEST")
    print(f"Loss: {loss:.4f}")
    print(f"F1-score (macro): {f1:.4f}")
    print(f"Balanced Accuracy: {acc:.4f}")

    # ============================
    # CLASSIFICATION REPORT
    # ============================

    print("\n📄 Classification Report:\n")

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASSES,
        zero_division=0
    )

    print(report)

    # ============================
    # CONFUSION MATRIX
    # ============================

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.title("Matriz de Confusión")

    plt.tight_layout()
    plt.show()

    return report, cm

def main():

    args=parse_args()

    set_seed(args.seed)

    print("Dispositivo:",DEVICE)

    print("Batch:",args.batch_size)

    train_loader,val_loader,test_loader=load_dataloaders(

        args.dataset_dir,

        args.batch_size

    )

    for model_key in args.models:

        train_one_model(

            model_key,

            train_loader,

            val_loader,

            test_loader,

            args

        )

if __name__=="__main__":

    main()