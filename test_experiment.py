
import torch
import time
from torch.utils.data import DataLoader, Subset

from source.dataset import EEGDataset
from source.models import ENIGMA
from source.training import (
    train_epoch,
    evaluate_epoch,
    prepare_optimizer,
)

device = torch.device("cpu")

# Load training data
print("Loading training dataset...")

train_ds = EEGDataset(
    config_name="alljoined_sub02",
    subjects=["sub-02"],
    split="train"
)

train_loader = DataLoader(
    Subset(train_ds, range(3200)),
    batch_size=32,
    shuffle=True,
    num_workers=0
)

# Load independent test data
print("Loading test dataset...")

test_ds = EEGDataset(
    config_name="alljoined_sub02",
    subjects=["sub-02"],
    split="test"
)

test_loader = DataLoader(
    test_ds,
    batch_size=200,
    shuffle=False,
    num_workers=0
)

# Initialize model
model = ENIGMA(
    32,
    250,
    ["sub-02"],
    embed_dim=1024
).to(device)

optimizer, scheduler = prepare_optimizer(
    model,
    0.0001,
    1,
    train_loader,
    0.3,
    10000
)

# Baseline
print("\nEvaluating before training...")

baseline = evaluate_epoch(
    model, test_loader, device,
    1.0, 0.5, 0.05, False
)

# Training
print("\nTraining on 3200 samples...")
start = time.time()

train_epoch(
    model,
    train_loader,
    optimizer,
    scheduler,
    device,
    1.0, 0.5, 0.05, False
)

training_time = time.time() - start

print("Training time:", round(training_time, 2), "seconds")

# Evaluation
print("\nEvaluating after training...")

after = evaluate_epoch(
    model, test_loader, device,
    1.0, 0.5, 0.05, False
)

# Comparison
print("\n========== RESULTS ==========")

for key in baseline:
    difference = after[key] - baseline[key]

    print(
        f"{key}:",
        f"Before={baseline[key]:.6f}",
        f"After={after[key]:.6f}",
        f"Difference={difference:+.6f}"
    )

# Save checkpoint
torch.save(
    model.state_dict(),
    "experiment_3200_checkpoint.pth"
)

print("\nCHECKPOINT SAVED")
print("EXPERIMENT COMPLETED")
