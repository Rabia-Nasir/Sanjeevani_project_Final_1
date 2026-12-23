"""
Reproducible PyTorch training loop for unimodal MLPs and multimodal fusion models.
Includes class-balanced CrossEntropyLoss, Macro-F1 early stopping, and temperature scaling.
"""

import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency smoothed class weights for imbalanced emotion datasets."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


@dataclass
class TrainResult:
    best_epoch: int
    best_val_macro_f1: float
    temperature: float
    history: List[Dict[str, float]]


def _forward_batch(model: nn.Module, batch: Dict[str, torch.Tensor], device: str) -> torch.Tensor:
    if "bio" in batch and getattr(model, "has_bio", False):
        logits, _ = model(
            text=batch["text"].to(device),
            audio=batch["audio"].to(device),
            bio=batch["bio"].to(device),
            text_mask=batch["text_mask"].to(device),
            audio_mask=batch["audio_mask"].to(device),
            bio_mask=batch["bio_mask"].to(device),
        )
        return logits
    if hasattr(model, "text_proj") and hasattr(model, "audio_proj"):
        logits, _ = model(
            text=batch["text"].to(device),
            audio=batch["audio"].to(device),
            text_mask=batch["text_mask"].to(device),
            audio_mask=batch["audio_mask"].to(device),
        )
        return logits
    # UnimodalMLP fallback (expects single tensor in `modality_key`)
    raise ValueError("Use train_unimodal_mlp() or pass a multimodal fusion model.")


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cpu",
    unimodal_key: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in loader:
        if unimodal_key is not None:
            logits = model(batch[unimodal_key].to(device))
        else:
            logits = _forward_batch(model, batch, device)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(batch["label"].cpu().numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fits scalar temperature T > 0 on validation logits to minimize NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    train_labels: np.ndarray,
    epochs: int = 30,
    patience: int = 6,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    class_weighted_loss: bool = True,
    calibrate_temperature: bool = True,
    unimodal_key: Optional[str] = None,
    device: str = "cpu",
    seed: int = 42,
) -> TrainResult:
    """Trains a PyTorch model with early stopping on validation Macro-F1."""
    set_seed(seed)
    model = model.to(device)

    weight_tensor = compute_class_weights(train_labels, num_classes).to(device) if class_weighted_loss else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0

        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["label"].to(device)
            if unimodal_key is not None:
                logits = model(batch[unimodal_key].to(device))
            else:
                logits = _forward_batch(model, batch, device)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs

        scheduler.step()
        train_loss = total_loss / max(1, n_samples)

        val_logits, val_y = predict_logits(model, val_loader, device=device, unimodal_key=unimodal_key)
        val_preds = np.argmax(val_logits, axis=-1)
        val_macro_f1 = float(f1_score(val_y, val_preds, average="macro", zero_division=0))

        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_macro_f1": val_macro_f1})

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    temperature = 1.0
    if calibrate_temperature:
        val_logits, val_y = predict_logits(model, val_loader, device=device, unimodal_key=unimodal_key)
        temperature = fit_temperature(val_logits, val_y)

    return TrainResult(
        best_epoch=best_epoch,
        best_val_macro_f1=round(best_f1, 4),
        temperature=round(temperature, 4),
        history=history,
    )
