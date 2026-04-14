"""
CIFAR-10 CNN training script for autoresearch-lite.
This file is the ONLY file the LLM agent modifies.

Output format (printed to stdout at the end):
    val_accuracy=0.7530
    training_seconds=28.4
    total_seconds=35.1
    peak_memory_mb=1024.5
    num_params_K=156.2
    num_epochs=10
"""

import time
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# ============================================================
# HYPERPARAMETERS — The agent modifies these
# ============================================================
BATCH_SIZE = 128
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 10
OPTIMIZER = "sgd"  # "sgd", "adam", "adamw"
LR_SCHEDULER = "cosine"  # "cosine", "step", "none"
DROPOUT = 0.0

# Architecture
NUM_FILTERS_1 = 32
NUM_FILTERS_2 = 64
NUM_FILTERS_3 = 128
FC_SIZE = 256
USE_BATCHNORM = True
ACTIVATION = "relu"  # "relu", "gelu", "silu"

# Data augmentation
USE_HORIZONTAL_FLIP = True
USE_RANDOM_CROP = True
USE_COLOR_JITTER = False

# Time budget (seconds) — DO NOT MODIFY
TIME_BUDGET = 60


# ============================================================
# MODEL
# ============================================================
def get_activation():
    if ACTIVATION == "relu":
        return nn.ReLU(inplace=True)
    elif ACTIVATION == "gelu":
        return nn.GELU()
    elif ACTIVATION == "silu":
        return nn.SiLU(inplace=True)
    else:
        return nn.ReLU(inplace=True)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers1 = [nn.Conv2d(3, NUM_FILTERS_1, 3, padding=1)]
        if USE_BATCHNORM:
            layers1.append(nn.BatchNorm2d(NUM_FILTERS_1))
        layers1.append(get_activation())
        layers1.append(nn.MaxPool2d(2, 2))
        self.block1 = nn.Sequential(*layers1)

        layers2 = [nn.Conv2d(NUM_FILTERS_1, NUM_FILTERS_2, 3, padding=1)]
        if USE_BATCHNORM:
            layers2.append(nn.BatchNorm2d(NUM_FILTERS_2))
        layers2.append(get_activation())
        layers2.append(nn.MaxPool2d(2, 2))
        self.block2 = nn.Sequential(*layers2)

        layers3 = [nn.Conv2d(NUM_FILTERS_2, NUM_FILTERS_3, 3, padding=1)]
        if USE_BATCHNORM:
            layers3.append(nn.BatchNorm2d(NUM_FILTERS_3))
        layers3.append(get_activation())
        layers3.append(nn.MaxPool2d(2, 2))
        self.block3 = nn.Sequential(*layers3)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(DROPOUT),
            nn.Linear(NUM_FILTERS_3 * 4 * 4, FC_SIZE),
            get_activation(),
            nn.Dropout(DROPOUT),
            nn.Linear(FC_SIZE, 10),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x


# ============================================================
# DATA
# ============================================================
def get_transforms():
    train_transforms = []
    if USE_RANDOM_CROP:
        train_transforms.append(transforms.RandomCrop(32, padding=4))
    if USE_HORIZONTAL_FLIP:
        train_transforms.append(transforms.RandomHorizontalFlip())
    if USE_COLOR_JITTER:
        train_transforms.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))
    train_transforms.extend([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    test_transforms = [
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ]
    return transforms.Compose(train_transforms), transforms.Compose(test_transforms)


# ============================================================
# TRAINING
# ============================================================
def main():
    total_start = time.time()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Data
    train_transform, test_transform = get_transforms()
    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )
    pin = device.type == "cuda"
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=pin
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=256, shuffle=False, num_workers=2, pin_memory=pin
    )

    # Model
    model = SimpleCNN().to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1000.0

    # Loss
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    if OPTIMIZER == "sgd":
        optimizer = optim.SGD(
            model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY
        )
    elif OPTIMIZER == "adam":
        optimizer = optim.Adam(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
    elif OPTIMIZER == "adamw":
        optimizer = optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
    else:
        optimizer = optim.SGD(
            model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY
        )

    # Scheduler
    if LR_SCHEDULER == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    elif LR_SCHEDULER == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, NUM_EPOCHS // 3), gamma=0.1)
    else:
        scheduler = None

    # Train
    train_start = time.time()
    epochs_completed = 0
    for epoch in range(NUM_EPOCHS):
        elapsed = time.time() - total_start
        if elapsed > TIME_BUDGET:
            break

        model.train()
        for inputs, targets in trainloader:
            if time.time() - total_start > TIME_BUDGET:
                break
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        if scheduler is not None:
            scheduler.step()
        epochs_completed += 1

    training_seconds = time.time() - train_start

    # Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    val_accuracy = correct / total
    total_seconds = time.time() - total_start

    # Memory
    if device.type == "mps":
        peak_memory_mb = torch.mps.driver_allocated_memory() / 1024 / 1024
    elif device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    else:
        peak_memory_mb = 0.0

    # Output — DO NOT MODIFY THIS FORMAT
    print(f"val_accuracy={val_accuracy:.6f}")
    print(f"training_seconds={training_seconds:.1f}")
    print(f"total_seconds={total_seconds:.1f}")
    print(f"peak_memory_mb={peak_memory_mb:.1f}")
    print(f"num_params_K={num_params:.1f}")
    print(f"num_epochs={epochs_completed}")


if __name__ == "__main__":
    main()
