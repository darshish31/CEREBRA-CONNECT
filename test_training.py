import torch
from torch.utils.data import DataLoader, Subset
from source.training import get_dataloaders, train_epoch, prepare_optimizer
from source.models import ENIGMA

print("Loading EEG dataset...")

train_loader, _ = get_dataloaders(
    config_name="alljoined_sub02",
    subjects=["sub-02"],
    batch_size=8
)

small_dataset = Subset(train_loader.dataset, range(16))

small_loader = DataLoader(
    small_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = ENIGMA(
    32, 250,
    subjects=["sub-02"],
    embed_dim=1024
).to(device)

optimizer, scheduler = prepare_optimizer(
    model=model,
    max_lr=3e-4,
    num_epochs=2,
    train_dataloader=small_loader,
    pct_start=0.3,
    final_div_factor=1000
)
print("Starting two-batch training test...")

results = train_epoch(
    model=model,
    dataloader=small_loader,
    optimizer=optimizer,
    lr_scheduler=scheduler,
    device=device,
    mse_loss_scale=1.0,
    retrieval_img_loss_scale=0.5,
    retrieval_txt_loss_scale=0.05,
    retrieval_only=False
)

print("TWO-BATCH TRAINING: SUCCESS")
print("Results:", results)

torch.save(model.state_dict(), "test_checkpoint.pth")
print("CHECKPOINT SAVE: SUCCESS")
