#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


ECOLE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ECOLE_ROOT))
_SRC_ROOT = str(ECOLE_ROOT.parents[1])  # repo src/, for the shared common.* modules
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)

from common.repro import freeze_performer_projections, gpu_name, run_info, set_seed  # noqa: E402
from common.timing import Timer, write_json  # noqa: E402

from ecole_epoch_common import (  # noqa: E402
    EcoleRawPredictionDataset,
    build_model,
    load_stats,
    make_dataloader_kwargs,
    message,
    prepare_model_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ECOLE exon-level inference for one checkpoint.")
    parser.add_argument("--model", required=True, help="Path to ECOLE .pt checkpoint.")
    parser.add_argument("--input", required=True, help="A *_labeled_data.npy file or a directory containing them.")
    parser.add_argument("--output", required=True, help="Directory for per-sample prediction CSVs.")
    parser.add_argument("--stats_path", required=True, help="Path to ecole_stats.txt.")
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default 0). Inference is deterministic either way.")
    return parser.parse_args()


def resolve_input_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(input_path.glob("*_labeled_data.npy"))
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def get_item(batch: dict, key: str, index: int):
    value = batch[key]
    if torch.is_tensor(value):
        return value[index].item()
    return value[index]


def main() -> None:
    args = parse_args()

    model_path = Path(args.model).resolve()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    stats_path = Path(args.stats_path).resolve()

    if args.num_workers < 0:
        raise ValueError("--num_workers must be >= 0")
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    if not stats_path.is_file():
        raise FileNotFoundError(f"Stats file not found: {stats_path}")

    npy_paths = resolve_input_files(input_path)
    if not npy_paths:
        raise FileNotFoundError(f"No *_labeled_data.npy files found under {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)  # before any model or tensor is moved to the GPU
    total_timer = Timer().start()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    mean_value, std_value = load_stats(stats_path)
    model = build_model(model_path, device)
    n_frozen = freeze_performer_projections(model)
    message(f"Seed: {args.seed}; Performer projections frozen in {n_frozen} attention modules (no redraw at inference)")
    write_json(
        output_dir / "run_config.json",
        {
            "script": "src/baselines/ecole/predict.py",
            "args": vars(args),
            "seed": args.seed,
            "performer_modules_frozen": n_frozen,
            "run_info": run_info(),
        },
    )
    per_sample_timing = []

    message(f"Device: {device}")
    message(f"Model: {model_path}")
    message(f"Input: {input_path}")
    message(f"Output: {output_dir}")
    message(f"Batch size: {args.batch_size}; num_workers: {args.num_workers}")

    with torch.inference_mode():
        for npy_path in npy_paths:
            sample_name = npy_path.stem
            message(f"Processing sample: {sample_name}")
            sample_timer = Timer().start()
            dataset = EcoleRawPredictionDataset(npy_path)
            if len(dataset) == 0:
                message(f"No valid exons after length filtering for {npy_path.name}; skipping.")
                continue

            loader = DataLoader(
                dataset,
                **make_dataloader_kwargs(
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    shuffle=False,
                    use_cuda=use_cuda,
                ),
            )

            rows = []
            for batch in tqdm(loader, desc=f"Predicting {sample_name}", leave=False):
                exons, real_mask = prepare_model_batch(batch["exon"], mean_value, std_value, device)
                logits = model(exons, real_mask)
                predictions = torch.argmax(logits, dim=1).cpu().numpy()

                for idx, predicted_label in enumerate(predictions):
                    rows.append(
                        {
                            "chr": get_item(batch, "chr", idx),
                            "start": int(get_item(batch, "start", idx)),
                            "end": int(get_item(batch, "end", idx)),
                            "predicted_label": int(predicted_label),
                            "semi_ground_truth_label": get_item(batch, "label_text", idx),
                        }
                    )

            output_path = output_dir / f"{sample_name}.csv"
            pd.DataFrame(rows).to_csv(output_path, index=False)
            per_sample_timing.append({"sample": sample_name, "n_targets_predicted": len(rows), "seconds": sample_timer.stop()})
            message(f"Saved predictions: {output_path} ({per_sample_timing[-1]['seconds']:.2f} s)")

    write_json(
        output_dir / "timing_predict.json",
        {
            "per_sample": per_sample_timing,
            "total_seconds": total_timer.stop(),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "gpu": gpu_name(),
            "model": str(model_path),
        },
    )
    message("Sparse ECOLE inference complete.")


if __name__ == "__main__":
    main()
