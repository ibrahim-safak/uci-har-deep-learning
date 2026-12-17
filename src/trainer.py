"""PyTorch eğitim döngüsü, zaman serisi veri artırma ve yeniden üretilebilirlik yardımcıları."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from .config import (
    CHECKPOINTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    DEFAULT_WEIGHT_DECAY,
)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Tüm rastgelelik kaynaklarını sabitleyerek deneylerin tekrarlanabilirliğini sağlar."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Uygun donanım hızlandırıcısını (CUDA GPU > CPU) seçer."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class HARArrayDataset(Dataset):
    """NumPy dizilerini PyTorch Dataset olarak sarar; eğitimde isteğe bağlı zaman serisi artırma uygular."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        jitter_std: float = 0.025,
        scale_std: float = 0.05,
        max_shift: int = 4,
    ) -> None:
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment and (self.X.ndim == 3)
        self.jitter_std = jitter_std
        self.scale_std = scale_std
        self.max_shift = max_shift

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        if self.augment:
            # 1) Hafif Gauss sensör gürültüsü (jitter)
            x = x + torch.randn_like(x) * self.jitter_std
            # 2) Kanal bazlı küçük ölçekleme (farklı denek/telefon hassasiyeti simülasyonu)
            scale = 1.0 + torch.randn(1, x.shape[-1]) * self.scale_std
            x = x * scale
            # 3) Küçük zamansal kaydırma (±4 adım = ±0.08 sn)
            shift = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item())
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=0)
        return x, self.y[idx]


@dataclass
class TrainingHistory:
    """Her epoch sonunda kaydedilen eğitim ve doğrulama metrikleri."""

    model_key: str
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    val_macro_f1: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_macro_f1: float = 0.0
    total_train_time_s: float = 0.0


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * yb.size(0)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(yb.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    avg_loss = total_loss / len(y_true)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def train_model(
    model: nn.Module,
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    patience: int = DEFAULT_PATIENCE,
    use_augmentation: bool = True,
    checkpoint_dir: Path = CHECKPOINTS_DIR,
    seed: int = DEFAULT_SEED,
) -> tuple[nn.Module, TrainingHistory]:
    """Modeli eğitir, doğrulama Macro-F1'e göre erken durdurma uygular ve en iyi ağırlıkları yükler.

    Not: Test kümesi bu fonksiyona kesinlikle verilmez; model seçimi ve erken durdurma
    yalnızca denek bazlı doğrulama kümesi (X_val, y_val) üzerinden yapılır.
    """
    set_seed(seed)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)

    train_ds = HARArrayDataset(X_train, y_train, augment=use_augmentation)
    val_ds = HARArrayDataset(X_val, y_val, augment=False)

    # BatchNorm1d son mini-batch'te 1 örnek kalırsa hata verebileceğinden drop_last güvenlik kontrolü
    drop_last = (len(train_ds) % batch_size) == 1
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-5
    )

    history = TrainingHistory(model_key=model_key)
    best_state = copy.deepcopy(model.state_dict())
    best_val_f1 = -1.0
    no_improve = 0
    ckpt_path = checkpoint_dir / f"{model_key}_best.pt"

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * yb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += yb.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc, val_f1 = _evaluate_loader(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.train_acc.append(train_acc)
        history.val_acc.append(val_acc)
        history.val_macro_f1.append(val_f1)
        history.lr.append(current_lr)

        scheduler.step(val_f1)

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            history.best_val_macro_f1 = val_f1
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, ckpt_path)
            no_improve = 0
            marker = " *"
        else:
            no_improve += 1
            marker = ""

        if epoch == 1 or epoch % 5 == 0 or marker or no_improve >= patience:
            print(
                f"[{model_key:15s}] Epoch {epoch:02d}/{epochs:02d} | "
                f"TrLoss: {train_loss:.4f} TrAcc: {train_acc*100:5.2f}% | "
                f"ValLoss: {val_loss:.4f} ValAcc: {val_acc*100:5.2f}% ValF1: {val_f1*100:5.2f}% | "
                f"LR: {current_lr:.1e}{marker}"
            )

        if no_improve >= patience:
            print(
                f"[{model_key:15s}] Erken durdurma (Epoch {epoch}): "
                f"En iyi Val Macro-F1 = {best_val_f1*100:.2f}% (Epoch {history.best_epoch})"
            )
            break

    history.total_train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, history
