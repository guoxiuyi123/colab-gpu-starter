"""Reusable PyTorch GPU training template for Google Colab + Google Drive.

Features:
- Automatic CUDA detection and mixed precision (BF16 on L4/A100, FP16 on T4)
- Atomic checkpoint writes (latest.pt / best.pt) safe against Colab disconnects
- Seamless auto-resume (--resume) from Google Drive checkpoints
- Structured JSONL epoch metrics + final summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    """Write checkpoint to a temporary file first, then atomically replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def select_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype | None:
    if not use_amp or device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# === Replace model & dataset below with your own task ===
def build_datasets(num_train: int = 2048, num_val: int = 512, in_dim: int = 64, num_classes: int = 10):
    g = torch.Generator().manual_seed(0)
    x_train = torch.randn(num_train, in_dim, generator=g)
    y_train = torch.randint(0, num_classes, (num_train,), generator=g)
    x_val = torch.randn(num_val, in_dim, generator=g)
    y_val = torch.randint(0, num_classes, (num_val,), generator=g)
    return TensorDataset(x_train, y_train), TensorDataset(x_val, y_val)


def build_model(in_dim: int = 64, hidden_dim: int = 256, num_classes: int = 10) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, num_classes),
    )


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, amp_dtype: torch.dtype | None) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(xb)
                    loss = criterion(logits, yb)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
            bs = yb.size(0)
            total_loss += loss.item() * bs
            total_correct += (logits.argmax(dim=-1) == yb).sum().item()
            total_samples += bs
    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch Colab GPU starter training script")
    parser.add_argument("--run-name", type=str, default="demo-run", help="Experiment run name")
    parser.add_argument("--output-dir", type=str, default="./outputs/demo-run", help="Directory for checkpoints and metrics")
    parser.add_argument("--epochs", type=int, default=5, help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-every", type=int, default=1, help="Save latest.pt every N epochs")
    parser.add_argument("--resume", action="store_true", help="Resume from output-dir/latest.pt if present")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = output_dir / "latest.pt"
    best_ckpt = output_dir / "best.pt"
    metrics_file = output_dir / "metrics.jsonl"
    summary_file = output_dir / "summary.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = select_amp_dtype(device, use_amp=not args.no_amp)
    use_grad_scaler = amp_dtype == torch.float16

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Info] Run={args.run_name} | Device={device} ({gpu_name}) | AMP={amp_dtype}")
    print(f"[Info] Output directory: {output_dir.resolve()}")

    train_ds, val_ds = build_datasets()
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin_memory)

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if device.type == "cuda" else None

    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[Resume] Loaded {latest_ckpt} (completed epoch {ckpt['epoch']}, best_val_loss={best_val_loss:.4f})")
    elif args.resume:
        print(f"[Resume] No existing checkpoint at {latest_ckpt}; starting fresh from epoch 1.")

    if start_epoch > args.epochs:
        print(f"[Done] Already reached target epochs ({start_epoch - 1}/{args.epochs}). Nothing to train.")
        return

    t0 = time.time()
    last_record: dict[str, Any] | None = None

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                if scaler is not None and use_grad_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            bs = yb.size(0)
            train_loss_sum += loss.item() * bs
            train_samples += bs

        train_loss = train_loss_sum / max(train_samples, 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, amp_dtype)
        elapsed = time.time() - epoch_start

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "best_val_loss": round(best_val_loss, 6),
            "epoch_sec": round(elapsed, 3),
        }
        last_record = record

        with metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | time={elapsed:.2f}s"
            + (" [BEST]" if is_best else "")
        )

        ckpt_payload = {
            "epoch": epoch,
            "run_name": args.run_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_val_loss": best_val_loss,
            "args": vars(args),
        }

        if epoch % max(args.save_every, 1) == 0 or epoch == args.epochs:
            atomic_torch_save(ckpt_payload, latest_ckpt)
        if is_best:
            atomic_torch_save(ckpt_payload, best_ckpt)

    total_sec = time.time() - t0
    summary = {
        "run_name": args.run_name,
        "device": str(device),
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype),
        "completed_epochs": args.epochs,
        "best_val_loss": round(best_val_loss, 6),
        "last_epoch": last_record,
        "total_sec": round(total_sec, 3),
    }
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Done] Training finished in {total_sec:.2f}s. Summary saved to {summary_file}")


if __name__ == "__main__":
    main()
