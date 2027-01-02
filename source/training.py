
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import EEGDataset


class ClipLoss(nn.Module):

    def forward(
        self,
        eeg_features,
        target_features,
        logit_scale,
        identifiers,
    ):

        if eeg_features.shape[0] != target_features.shape[0]:
            raise ValueError("EEG and target batch sizes must match.")

        if len(identifiers) != eeg_features.shape[0]:
            raise ValueError("Identifier count must match batch size.")

        if eeg_features.shape[0] == 0:
            raise ValueError("Empty batch received.")

        if isinstance(logit_scale, torch.Tensor):
            scale = logit_scale
        else:
            scale = torch.as_tensor(
                logit_scale,
                device=eeg_features.device,
                dtype=eeg_features.dtype,
            )

        logits = scale * (eeg_features @ target_features.T)

        positive_mask = torch.tensor(
            [
                [a == b for b in identifiers]
                for a in identifiers
            ],
            device=logits.device,
            dtype=torch.bool,
        )

        def multi_positive_loss(scores, mask):

            log_denominator = torch.logsumexp(
                scores,
                dim=1,
            )

            positive_scores = scores.masked_fill(
                ~mask,
                float("-inf"),
            )

            log_numerator = torch.logsumexp(
                positive_scores,
                dim=1,
            )

            return (log_denominator - log_numerator).mean()

        loss_eeg_to_target = multi_positive_loss(
            logits,
            positive_mask,
        )

        loss_target_to_eeg = multi_positive_loss(
            logits.T,
            positive_mask.T,
        )

        return (
            loss_eeg_to_target + loss_target_to_eeg
        ) / 2


def train_epoch(
    model,
    dataloader,
    optimizer,
    lr_scheduler,
    device,
    mse_loss_scale,
    retrieval_img_loss_scale,
    retrieval_txt_loss_scale,
    retrieval_only,
):
    """Train loop for one epoch."""

    mse = nn.MSELoss()
    InfoNCE = ClipLoss()

    model.train()

    for batch in dataloader:

        optimizer.zero_grad()

        eeg_data = batch.eeg.to(device, non_blocking=True)

        img_features = batch.img_vector.to(
            device, non_blocking=True
        )

        img_features_norm = batch.img_vector_norm.to(
            device, non_blocking=True
        )

        txt_features_norm = batch.txt_vector_norm.to(
            device, non_blocking=True
        )

        subjects = batch.subject

        if retrieval_only:
            logit_scale = model.logit_scale
        else:
            logit_scale = 1

        backbone = model(eeg_data, subjects)

        # MSE loss
        mse_loss = (
            mse(backbone, img_features) * mse_loss_scale
        )

        # Multi-positive image contrastive loss
        contrastive_loss_img = (
            InfoNCE(
                backbone,
                img_features_norm,
                logit_scale,
                batch.img_path,
            )
            * retrieval_img_loss_scale
        )

        # Multi-positive text contrastive loss
        contrastive_loss_txt = (
            InfoNCE(
                backbone,
                txt_features_norm,
                logit_scale,
                batch.category,
            )
            * retrieval_txt_loss_scale
        )

        loss = (
            mse_loss
            + contrastive_loss_img
            + contrastive_loss_txt
        )

        # Backpropagation
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        optimizer.step()
        lr_scheduler.step()


def evaluate_epoch(
    model,
    dataloader,
    device,
    mse_loss_scale,
    retrieval_img_loss_scale,
    retrieval_txt_loss_scale,
    retrieval_only,
):
    """Evaluate model and calculate average losses."""

    mse = nn.MSELoss()
    InfoNCE = ClipLoss()

    loss_total = 0.0
    mse_total = 0.0
    contrastive_img_total = 0.0
    contrastive_txt_total = 0.0

    num_batches = 0

    model.eval()

    with torch.no_grad():

        for batch in dataloader:

            eeg_data = batch.eeg.to(
                device, non_blocking=True
            )

            img_features = batch.img_vector.to(
                device, non_blocking=True
            )

            img_features_norm = batch.img_vector_norm.to(
                device, non_blocking=True
            )

            txt_features_norm = batch.txt_vector_norm.to(
                device, non_blocking=True
            )

            subjects = batch.subject

            if retrieval_only:
                logit_scale = model.logit_scale
            else:
                logit_scale = 1

            backbone = model(eeg_data, subjects)

            # MSE loss
            mse_loss = (
                mse(backbone, img_features)
                * mse_loss_scale
            )

            # Multi-positive image contrastive loss
            contrastive_loss_img = (
                InfoNCE(
                    backbone,
                    img_features_norm,
                    logit_scale,
                    batch.img_path,
                )
                * retrieval_img_loss_scale
            )

            # Multi-positive text contrastive loss
            contrastive_loss_txt = (
                InfoNCE(
                    backbone,
                    txt_features_norm,
                    logit_scale,
                    batch.category,
                )
                * retrieval_txt_loss_scale
            )

            loss = (
                mse_loss
                + contrastive_loss_img
                + contrastive_loss_txt
            )

            loss_total += loss.item()
            mse_total += mse_loss.item()
            contrastive_img_total += contrastive_loss_img.item()
            contrastive_txt_total += contrastive_loss_txt.item()

            num_batches += 1

    if num_batches == 0:
        raise ValueError("Evaluation dataloader is empty.")

    results = {
        "loss": loss_total / num_batches,
        "mse_loss": mse_total / num_batches,
        "image_contrastive_loss": (
            contrastive_img_total / num_batches
        ),
        "text_contrastive_loss": (
            contrastive_txt_total / num_batches
        ),
    }

    print("\nEvaluation Results:")

    for name, value in results.items():
        print(f"{name}: {value:.6f}")

    return results


def get_dataloaders(
    config_name,
    subjects,
    batch_size,
):

    # Training dataset
    train_dataset = EEGDataset(
        config_name=config_name,
        subjects=subjects,
        split="train",
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=1,
        drop_last=True,
        pin_memory=False,
        persistent_workers=True,
    )

    # Testing dataset
    test_dataset = EEGDataset(
        config_name=config_name,
        subjects=subjects,
        split="test",
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=200,
        drop_last=False,
        pin_memory=False,
        persistent_workers=False,
    )

    return train_dataloader, test_dataloader


def prepare_optimizer(
    model,
    max_lr,
    num_epochs,
    train_dataloader,
    pct_start,
    final_div_factor,
):

    no_decay = [
        "bias",
        "LayerNorm.bias",
        "LayerNorm.weight",
    ]

    backbone = [
        (n, p) for n, p in model.named_parameters()
    ]

    backbone_params_decay = [
        p for n, p in backbone
        if not any(nd in n for nd in no_decay)
    ]

    backbone_params_no_decay = [
        p for n, p in backbone
        if any(nd in n for nd in no_decay)
    ]

    opt_grouped_parameters = [
        {
            "params": backbone_params_decay,
            "weight_decay": 1e-2,
            "lr": max_lr,
        },
        {
            "params": backbone_params_no_decay,
            "weight_decay": 0.0,
            "lr": max_lr,
        },
    ]

    optimizer = torch.optim.AdamW(
        opt_grouped_parameters,
        lr=max_lr,
    )

    param_group_lrs = [
        group["lr"] for group in opt_grouped_parameters
    ]

    total_steps = int(
        num_epochs * len(train_dataloader)
    )

    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=param_group_lrs,
        total_steps=total_steps,
        final_div_factor=final_div_factor,
        pct_start=pct_start,
        anneal_strategy="cos",
    )

    return optimizer, lr_scheduler
