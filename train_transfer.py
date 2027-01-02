
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

ROOT = Path(".")
DATA_DIR = ROOT / "raw_data_clean"
MANIFEST = ROOT / "split_manifests" / "leafcheck_split_seed42.csv"
OUTPUT = ROOT / "checkpoints"
RESULTS = ROOT / "training_results"

BATCH_SIZE = 32
WORKERS = 4
IMG_SIZE = 224

STAGE1_EPOCHS = 5
STAGE2_EPOCHS = 12

PATIENCE = 4
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)




class LeafDataset(Dataset):
    def __init__(self, rows, class_to_idx, training=False):
        self.rows = rows
        self.class_to_idx = class_to_idx

        if training:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(8),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = DATA_DIR / row["path"]

        with Image.open(path) as source:
            rgba = source.convert("RGBA")
            background = Image.new(
                "RGBA", rgba.size, (255, 255, 255, 255)
            )
            image = Image.alpha_composite(
                background, rgba
            ).convert("RGB")

        image = self.transform(image)
        label = self.class_to_idx[row["class"]]

        return image, label



def load_manifest():
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    classes = sorted({row["class"] for row in rows})
    class_to_idx = {name: i for i, name in enumerate(classes)}

    splits = {
        split: [r for r in rows if r["split"] == split]
        for split in ("train", "validation", "test")
    }

    if len(classes) != 26:
        raise ValueError(f"Expected 26 classes, found {len(classes)}")

    for split, selected in splits.items():
        if not selected:
            raise ValueError(f"Empty split: {split}")

        if {r["class"] for r in selected} != set(classes):
            raise ValueError(f"Missing classes in {split}")

        for row in selected:
            if not (DATA_DIR / row["path"]).is_file():
                raise FileNotFoundError(row["path"])

    group_splits = defaultdict(set)
    hash_splits = defaultdict(set)

    for row in rows:
        group_splits[row["group_id"]].add(row["split"])
        hash_splits[row["sha256"]].add(row["split"])

    assert all(len(s) == 1 for s in group_splits.values())
    assert all(len(s) == 1 for s in hash_splits.values())

    for row in rows:
        if (
            row["split"] in ("validation", "test")
            and row["group_id"].startswith("moringa|")
            and "_aug" in Path(row["path"]).stem.lower()
        ):
            raise ValueError("Augmented Moringa image in evaluation")

    print("Manifest validation passed.")
    print("Classes:", len(classes))

    for split, selected in splits.items():
        print(f"{split}: {len(selected)} images")

    return classes, class_to_idx, splits


def make_loader(rows, class_to_idx, training):
    dataset = LeafDataset(rows, class_to_idx, training)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=training,
        num_workers=WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=WORKERS > 0,
    )


def evaluate(model, loader, criterion=None):
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with torch.cuda.amp.autocast(
                enabled=DEVICE.type == "cuda"
            ):
                outputs = model(images)

                if criterion is not None:
                    total_loss += (
                        criterion(outputs, labels).item() * labels.size(0)
                    )

            predictions.extend(outputs.argmax(1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    return (
        np.array(targets),
        np.array(predictions),
        total_loss / len(loader.dataset) if criterion else None,
    )


def train_epoch(model, loader, optimizer, criterion, scaler):
    model.train()

    # Keep pretrained BatchNorm statistics fixed.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    running_loss = 0.0

    progress = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(
            enabled=DEVICE.type == "cuda"
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * labels.size(0)
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / len(loader.dataset)


def main():
    seed_everything(SEED)

    OUTPUT.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "VRAM:",
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
            "GB",
        )

    classes, class_to_idx, splits = load_manifest()

    train_loader = make_loader(
        splits["train"], class_to_idx, True
    )
    val_loader = make_loader(
        splits["validation"], class_to_idx, False
    )
    test_loader = make_loader(
        splits["test"], class_to_idx, False
    )

    counts = Counter(r["class"] for r in splits["train"])
    total = sum(counts.values())

    weights = torch.tensor(
        [np.sqrt(total / counts[c]) for c in classes],
        dtype=torch.float32,
    )
    weights = weights / weights.mean()
    weights = weights.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)

    print("\nLoading ImageNet-pretrained MobileNetV2...")

    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    )
    model.classifier[1] = nn.Linear(
        model.last_channel, len(classes)
    )
    model = model.to(DEVICE)

    checkpoint = OUTPUT / "leafcheck_mobilenetv2_candidate.pth"
    history_file = RESULTS / "training_history_candidate.csv"

    history = []
    best_score = -1.0

    scaler = torch.cuda.amp.GradScaler(
        enabled=DEVICE.type == "cuda"
    )

    stages = [
        ("Stage 1: frozen backbone", STAGE1_EPOCHS),
        ("Stage 2: partial fine-tuning", STAGE2_EPOCHS),
    ]

    for stage_number, (stage_name, epochs) in enumerate(stages):
        print(f"\n{'=' * 55}")
        print(stage_name)
        print("=" * 55)

        if stage_number == 0:
            for parameter in model.features.parameters():
                parameter.requires_grad = False

            optimizer = torch.optim.AdamW(
                model.classifier.parameters(),
                lr=1e-3,
                weight_decay=1e-4,
            )
        else:
            for parameter in model.features.parameters():
                parameter.requires_grad = False
            for parameter in model.features[14:].parameters():
                parameter.requires_grad = True

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": model.features[14:].parameters(),
                        "lr": 1e-5,
                    },
                    {
                        "params": model.classifier.parameters(),
                        "lr": 1e-4,
                    },
                ],
                weight_decay=1e-4,
            )
        bad_epochs = 0

        for epoch in range(epochs):
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, scaler
            )

            y_true, y_pred, val_loss = evaluate(
                model, val_loader, criterion
            )

            val_accuracy = accuracy_score(y_true, y_pred)
            val_macro_f1 = f1_score(
                y_true, y_pred, average="macro", zero_division=0
            )

            print(
                f"{stage_name} | Epoch {epoch + 1}/{epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val accuracy: {val_accuracy:.4f} | "
                f"Val macro-F1: {val_macro_f1:.4f}"
            )

            history.append({
                "stage": stage_name,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1,
            })

            if val_macro_f1 > best_score:
                best_score = val_macro_f1
                bad_epochs = 0

                torch.save({
                    "model_state": model.state_dict(),
                    "classes": classes,
                    "epoch": epoch + 1,
                    "stage": stage_name,
                    "val_macro_f1": best_score,
                    "architecture": "MobileNetV2",
                    "img_size": IMG_SIZE,
                    "mean": MEAN,
                    "std": STD,
                }, checkpoint)

                print("Saved new best checkpoint.")
            else:
                bad_epochs += 1

            if bad_epochs >= PATIENCE:
                print("Early stopping.")
                break

        with history_file.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "stage", "epoch", "train_loss", "val_loss",
                    "val_accuracy", "val_macro_f1",
                ],
            )
            writer.writeheader()
            writer.writerows(history)

    print("\nLoading best validation checkpoint...")

    saved = torch.load(
        checkpoint, map_location=DEVICE, weights_only=True
    )
    model.load_state_dict(saved["model_state"])

    print("Best validation macro-F1:", saved["val_macro_f1"])
    print("Best checkpoint epoch:", saved["epoch"])
    print("Best checkpoint stage:", saved["stage"])

    # Test set is evaluated only after model selection is complete.
    y_true, y_pred, test_loss = evaluate(
        model, test_loader, criterion
    )

    metrics = {
        "test_loss": test_loss,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
    }

    with (RESULTS / "test_metrics_candidate.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    matrix = confusion_matrix(
        y_true, y_pred, labels=list(range(len(classes)))
    )

    with (RESULTS / "confusion_matrix_candidate.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["class"] + classes)

        for cls, values in zip(classes, matrix):
            writer.writerow([cls] + values.tolist())

    print("\nFINAL TEST RESULTS")
    print("-" * 40)

    for key, value in metrics.items():
        if key != "classification_report":
            print(f"{key}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0,
    ))

    print("Best checkpoint:", checkpoint.resolve())
    print("Training history:", history_file.resolve())
    print("Test metrics:", (RESULTS / "test_metrics_candidate.json").resolve())
    print("Confusion matrix:", (RESULTS / "confusion_matrix_candidate.csv").resolve())


if __name__ == "__main__":
    main()
