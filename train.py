"""Train BH-UNet from cached or on-demand multispectral patches."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from constants import BACKGROUND_CLASS, NUM_CLASSES, NUM_CHANNELS
from dataset import BenthicPatchDataset
from model import BHUNet
from utils import seed_worker, set_seed


def weighted_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    ignore_index: int = BACKGROUND_CLASS,
) -> torch.Tensor:
    """Weighted pixel loss matching the notebook training objective."""
    log_probabilities = torch.log_softmax(logits, dim=1)
    channels = log_probabilities.shape[1]
    log_probabilities = log_probabilities.permute(0, 2, 3, 1).reshape(-1, channels)
    target = target.reshape(-1)
    valid = target != ignore_index
    selected_targets = target[valid]
    if selected_targets.numel() == 0:
        return logits.sum() * 0.0
    return -(log_probabilities[valid, selected_targets] * weight[selected_targets]).mean()


def elastic_net_penalty(model: BHUNet, l1_lambda: float, l2_lambda: float) -> torch.Tensor:
    """Apply the paper's explicit L1 and L2 model-weight penalties."""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    l1_penalty = sum(parameter.abs().sum() for parameter in parameters)
    l2_penalty = sum(parameter.square().sum() for parameter in parameters)
    return l1_lambda * l1_penalty + l2_lambda * l2_penalty


def run_epoch(
    model: BHUNet,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    optimizer: torch.optim.Optimizer | None = None,
    l1_lambda: float = 1e-5,
    l2_lambda: float = 1e-4,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    running_loss = 0.0
    correct = 0
    total = 0

    for images, masks in tqdm(loader, leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = weighted_cross_entropy(logits, masks, class_weights)
            if training:
                loss = loss + elastic_net_penalty(model, l1_lambda, l2_lambda)
                loss.backward()
                clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        running_loss += loss.item()
        predictions = logits.argmax(dim=1)
        valid = masks != BACKGROUND_CLASS
        correct += (predictions[valid] == masks[valid]).sum().item()
        total += valid.sum().item()

    return running_loss / max(1, len(loader)), correct / max(1, total)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Dataset root containing train/ and val/")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--l1-lambda", type=float, default=1e-5)
    parser.add_argument("--l2-lambda", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument(
        "--class-weights",
        type=float,
        nargs=NUM_CLASSES - 1,
        metavar=("SEAGRASS", "CORAL", "MACROALGAE", "SAND", "LAND", "OCEAN"),
        help="Optional loss weights for classes 0-5. Defaults to uniform weights.",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Add paper-aligned spectral variants for habitat-rich training patches",
    )
    parser.add_argument("--no-oversample", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = BenthicPatchDataset(
        data_dir=data_dir / "train",
        annotations_file=data_dir / "train" / "dataset_annotations.csv",
        cache_file=output_dir / "train_patches.pt",
        oversample=not args.no_oversample,
        augment=args.augment,
    )
    val_dataset = BenthicPatchDataset(
        data_dir=data_dir / "val",
        annotations_file=data_dir / "val" / "dataset_annotations.csv",
        cache_file=output_dir / "val_patches.pt",
    )

    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BHUNet(in_channels=NUM_CHANNELS, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    class_weights = torch.tensor(
        args.class_weights if args.class_weights is not None else [1.0] * (NUM_CLASSES - 1),
        device=device,
    )

    best_loss = float("inf")
    best_state = None
    stale_epochs = 0
    metrics = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            device,
            class_weights,
            optimizer,
            args.l1_lambda,
            args.l2_lambda,
        )
        with torch.no_grad():
            val_loss, val_accuracy = run_epoch(model, val_loader, device, class_weights)
        scheduler.step()
        metrics.append((epoch, train_loss, val_loss, train_accuracy, val_accuracy))
        print(
            f"Epoch {epoch:03d}: train loss={train_loss:.4f}, val loss={val_loss:.4f}, "
            f"train acc={train_accuracy:.2%}, val acc={val_accuracy:.2%}"
        )

        if val_loss < best_loss - args.min_delta:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
            torch.save(best_state, output_dir / "model.pth")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"[INFO] Early stopping after {epoch} epochs")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    with (output_dir / "training_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"])
        writer.writerows(metrics)


if __name__ == "__main__":
    main()
