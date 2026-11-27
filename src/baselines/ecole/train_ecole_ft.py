#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


ECOLE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ECOLE_ROOT))
_SRC_ROOT = str(ECOLE_ROOT.parents[1])  # repo src/, for the shared common.* modules
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)

from common.repro import dataloader_kwargs, gpu_name, run_info, seed_or_draw, set_seed  # noqa: E402
from common.timing import Timer, write_json  # noqa: E402

from ecole_epoch_common import (  # noqa: E402
    CNVcaller,
    EcoleFolderDataset,
    build_metric_row,
    load_stats,
    make_dataloader_kwargs,
    message,
    prepare_model_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ECOLE and save one checkpoint per epoch.")
    parser.add_argument("--input", required=True, help="Class-folder training dataset path.")
    parser.add_argument("--output", required=True, help="Directory for epoch checkpoints.")
    parser.add_argument("--base_model", required=True, help="Base ECOLE checkpoint to fine-tune from.")
    parser.add_argument("--stats_path", required=True, help="Path to ecole_stats.txt.")
    parser.add_argument("--epochs", type=int, required=True, help="Number of fine-tuning epochs.")
    parser.add_argument("--learning_rate", type=float, required=True, help="Learning rate.")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader worker count.")
    parser.add_argument("--noise_std", type=float, default=2.0, help="Gaussian noise std for valid read-depth positions.")
    parser.add_argument("--save_prefix", default="ecole_finetuned", help="Checkpoint filename prefix.")
    parser.add_argument("--gpu", default=None, help="Optional CUDA_VISIBLE_DEVICES value.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (shuffling, training noise, Performer features). Default: draw one; it is logged and saved.")
    return parser.parse_args()


def summarize_epoch(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float | int]:
    return build_metric_row(epoch=0, y_true=y_true, y_pred=y_pred)


def main() -> None:
    args = parse_args()
    seed = seed_or_draw(args.seed)
    message(f"Seed: {seed}" + (" (drawn; pass --seed to repeat this run)" if args.seed is None else ""))

    if args.gpu is not None and args.gpu != "":
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    input_dir = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    base_model = Path(args.base_model).resolve()
    stats_path = Path(args.stats_path).resolve()

    if args.epochs <= 0:
        raise ValueError("--epochs must be > 0")
    if args.num_workers < 0:
        raise ValueError("--num_workers must be >= 0")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Training dataset does not exist: {input_dir}")
    if not base_model.is_file():
        raise FileNotFoundError(f"Base ECOLE checkpoint does not exist: {base_model}")
    if not stats_path.is_file():
        raise FileNotFoundError(f"Stats file does not exist: {stats_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)  # before any model or tensor is moved to the GPU (also sets cudnn.benchmark = False)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    write_json(
        output_dir / "run_config.json",
        {
            "script": "src/baselines/ecole/train_ecole_ft.py",
            "args": vars(args),
            "seed": seed,
            "class_weights": [1.0, 10.0, 1.0],
            "run_info": run_info(),
        },
    )

    mean_value, std_value = load_stats(stats_path)
    dataset = EcoleFolderDataset(input_dir, noise_std=args.noise_std)
    loader = DataLoader(
        dataset,
        **make_dataloader_kwargs(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            use_cuda=use_cuda,
        ),
        **dataloader_kwargs(seed),
    )

    model = CNVcaller().to(device)
    state_dict = torch.load(base_model, map_location=device, weights_only=False)  # trusted: repo checkpoints or our own training outputs
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    criterion = nn.NLLLoss(weight=torch.tensor([1.0, 10.0, 1.0], dtype=torch.float32, device=device))

    message("Starting ECOLE fine-tuning")
    message(f"Device: {device}")
    message(f"Training dataset: {input_dir}")
    message(f"Samples: {len(dataset)}")
    message(f"Base model: {base_model}")
    message(f"Output directory: {output_dir}")
    message(f"Batch size: {args.batch_size}; num_workers: {args.num_workers}; noise_std: {args.noise_std}")

    total_timer = Timer().start()
    epoch_seconds = []
    for epoch in range(1, args.epochs + 1):
        epoch_timer = Timer().start()
        start_time = time.time()
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        epoch_true = []
        epoch_pred = []

        progress = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for exons, labels in progress:
            labels = labels.to(device, dtype=torch.long, non_blocking=True)
            exons, real_mask = prepare_model_batch(exons, mean_value, std_value, device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(exons, real_mask)
            loss = criterion(F.log_softmax(logits, dim=1), labels)
            loss.backward()
            optimizer.step()

            predictions = torch.argmax(logits.detach(), dim=1)
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((predictions == labels).sum().item())
            total_seen += int(batch_size)
            epoch_true.append(labels.detach().cpu().numpy())
            epoch_pred.append(predictions.cpu().numpy())

            progress.set_postfix(loss=f"{total_loss / max(total_seen, 1):.4f}")

        scheduler.step()

        y_true = np.concatenate(epoch_true) if epoch_true else np.empty((0,), dtype=np.int64)
        y_pred = np.concatenate(epoch_pred) if epoch_pred else np.empty((0,), dtype=np.int64)
        metrics = summarize_epoch(y_true, y_pred)
        train_loss = total_loss / max(total_seen, 1)
        train_acc = total_correct / max(total_seen, 1)

        checkpoint_path = output_dir / f"{args.save_prefix}_{epoch}ep.pt"
        torch.save(model.state_dict(), checkpoint_path)
        epoch_seconds.append(epoch_timer.stop())
        write_json(
            output_dir / "timing_train.json",
            {
                "epoch_seconds": epoch_seconds,
                "total_seconds": total_timer.seconds,
                "samples_per_epoch": len(dataset),
                "epochs_completed": epoch,
                "epochs_requested": args.epochs,
                "gpu": gpu_name(),
                "seed": seed,
            },
        )

        elapsed = int(time.time() - start_time)
        message(
            f"Epoch {epoch}/{args.epochs} finished in {elapsed // 60}m {elapsed % 60}s | "
            f"loss={train_loss:.4f} acc={train_acc:.4f} "
            f"precision_del={float(metrics['precision_del']):.4f} "
            f"precision_dup={float(metrics['precision_dup']):.4f} "
            f"recall_del={float(metrics['recall_del']):.4f} "
            f"recall_dup={float(metrics['recall_dup']):.4f}"
        )
        message(f"Saved checkpoint: {checkpoint_path}")

    message("Fine-tuning complete.")


if __name__ == "__main__":
    main()
