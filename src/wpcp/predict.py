#!/usr/bin/env python3
"""
WPCP prediction script.

This script loads a model trained with the advanced, dynamic architecture and runs
it on raw, multi-line .npy files.

It performs the same on-the-fly transformations as the training script:
1. Calculates raw signal statistics (min, max, mean, var).
2. Quantizes and pools the RDS signal.
3. Separately embeds the statistical features and the RDS sequence.
4. Outputs a comprehensive CSV with predictions and ground truth.

Update:
- --input can be either:
  (a) a single .npy file, or
  (b) a directory containing multiple .npy files
- --model_variant can load either:
  (a) cnvcaller-only checkpoints
  (b) finetuned checkpoints from the frozen WES->WGS encoder + CNVcaller architecture
"""

import os
import sys
import argparse
import datetime
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import TOKENIZERS, CNVcaller, CNVcallerWithFrozenWESEncoder, WES2WGSCNN  # noqa: F401
from features import INPUT_REPRS, ecole_positions, load_ecole_stats, parse_y_bins, raw_depth_stats, transform_exon, y_bins_label

_SRC_ROOT = str(Path(__file__).resolve().parents[1])  # repo src/, for the shared common.* modules
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)
from common.repro import freeze_performer_projections, gpu_name, run_info, set_seed  # noqa: E402
from common.timing import Timer, write_json  # noqa: E402


# ----------------------------
# Utils
# ----------------------------
def message(message_text: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ]\t WPCP:\t {message_text}")


def pad_sequences(sequences, maxlen: int, dtype=np.float32, padding: str = "post", value: float = -1.0):
    """
    Minimal local sequence-padding helper.
    Only implements what is used here: padding='post' and a fixed maxlen.
    """
    out = np.full((len(sequences), maxlen), value, dtype=dtype)
    for i, seq in enumerate(sequences):
        if seq is None:
            continue
        arr = np.asarray(seq, dtype=dtype)
        L = min(arr.shape[0], maxlen)
        if L > 0:
            if padding == "post":
                out[i, :L] = arr[:L]
            else:
                out[i, -L:] = arr[:L]
    return out


def chromosome_to_int(chromosome: object) -> int:
    chrom = str(chromosome).strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    chrom = chrom.upper()
    if chrom == "Y":
        return 23
    if chrom == "X":
        return 24
    return int(chrom)


WRAPPER_PREFIXES = ("module.", "_orig_mod.", "model.")


def _is_tensor_state_dict(obj) -> bool:
    return isinstance(obj, (dict, OrderedDict)) and any(torch.is_tensor(v) for v in obj.values())



def _to_tensor_state_dict(obj) -> OrderedDict:
    if not isinstance(obj, (dict, OrderedDict)):
        raise TypeError("Expected a dict-like checkpoint object.")
    return OrderedDict((str(k), v) for k, v in obj.items() if torch.is_tensor(v))



def _strip_leading_wrapper_prefixes(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key



def _normalize_state_dict_keys(state_dict: OrderedDict) -> OrderedDict:
    return OrderedDict((_strip_leading_wrapper_prefixes(k), v) for k, v in state_dict.items())



def extract_generic_state_dict(checkpoint_obj) -> OrderedDict:
    if isinstance(checkpoint_obj, nn.Module):
        return _normalize_state_dict_keys(_to_tensor_state_dict(checkpoint_obj.state_dict()))

    if _is_tensor_state_dict(checkpoint_obj):
        return _normalize_state_dict_keys(_to_tensor_state_dict(checkpoint_obj))

    if isinstance(checkpoint_obj, (dict, OrderedDict)):
        preferred_keys = ["state_dict", "model_state_dict", "model", "weights", "net", "network", "module"]
        for key in preferred_keys:
            if key in checkpoint_obj:
                try:
                    return extract_generic_state_dict(checkpoint_obj[key])
                except (TypeError, ValueError):
                    pass

        for value in checkpoint_obj.values():
            if isinstance(value, (dict, OrderedDict, nn.Module)):
                try:
                    return extract_generic_state_dict(value)
                except (TypeError, ValueError):
                    pass

    raise ValueError("Could not find a state_dict in the checkpoint.")



def infer_wes_encoder_base_channels(state_dict: OrderedDict) -> int:
    for key in ("wes_wgs_encoder.stem.0.weight", "stem.0.weight"):
        weight = state_dict.get(key)
        if weight is not None and weight.ndim == 3:
            return int(weight.shape[0])
    raise ValueError(
        "Could not infer WES->WGS encoder base_channels from checkpoint. "
        "Expected key wes_wgs_encoder.stem.0.weight in the finetuned checkpoint."
    )


def infer_model_variant_from_checkpoint_path(model_path: str):
    normalized = os.path.normpath(os.path.abspath(model_path))
    parts = normalized.split(os.sep)
    if "encoded" in parts:
        return "wes_encoder"
    if "clipped" in parts or "nopretrained" in parts:
        return "cnvcaller"
    return None


def infer_model_variant_from_state_dict(state_dict: OrderedDict) -> str:
    if any(key.startswith("wes_wgs_encoder.") for key in state_dict.keys()):
        return "wes_encoder"
    return "cnvcaller"


def infer_tokenizer_from_state_dict(state_dict: OrderedDict):
    if any(key.startswith("rds_embedding_linear.") for key in state_dict.keys()):
        return "linear"
    if any(key.startswith("rds_embedding_cnn.") for key in state_dict.keys()):
        return "cnn"
    return None


MODEL_SETTING_KEYS = ("tokenizer", "input_repr", "y_bins", "chunk_size", "include_extreme")


def prediction_model_settings(args) -> dict:
    return {
        "tokenizer": args.tokenizer,
        "input_repr": args.input_repr,
        "y_bins": y_bins_label(args.y_bins),
        "chunk_size": args.chunk_size,
        "include_extreme": bool(args.include_extreme),
    }


def check_against_run_config(model_path: str, settings: dict):
    """If run_config.json sits next to the checkpoint, stop on any mismatch with the prediction settings.

    With input_repr=ecole, chunk_size and y_bins are not used by the model and are not compared.
    Returns the path checked, or None if there is no run_config.json.
    """
    import json

    config_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "run_config.json")
    if not os.path.isfile(config_path):
        return None
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    trained = config.get("model_settings")
    if trained is None:  # run_config.json from before the model switches: defaults apply
        train_args = config.get("args", {})
        trained = {
            "tokenizer": train_args.get("tokenizer", "cnn"),
            "input_repr": train_args.get("input_repr", "window"),
            "y_bins": y_bins_label(train_args.get("y_bins")) if "y_bins" in train_args else None,
            "chunk_size": train_args.get("chunk_size"),
            "include_extreme": bool(train_args.get("include_extreme", False)),
        }
    keys = MODEL_SETTING_KEYS
    if settings.get("input_repr") == "ecole" or trained.get("input_repr") == "ecole":
        keys = ("input_repr", "tokenizer", "include_extreme")
    mismatches = []
    for key in keys:
        want, have = trained.get(key), settings.get(key)
        if want is None:
            continue
        if str(want) != str(have):
            mismatches.append(f"{key}: trained with {want!r}, prediction uses {have!r}")
    if mismatches:
        raise SystemExit(
            f"Prediction settings do not match {config_path}:\n  " + "\n  ".join(mismatches)
            + "\nPass the same --tokenizer/--input_repr/--chunk_size/--y_bins/--include_extreme as in training."
        )
    return config_path


# ----------------------------
# Dataset
# ----------------------------
class RawPredictionDataset(Dataset):
    def __init__(
        self,
        npy_file_path: str,
        y_bins: int,
        chunk_size: int,
        include_extreme: bool,
        preprocess_mode: str = "legacy",
        original_seq_len: int = 1000,
        max_tokens: int = 1000,
        input_repr: str = "window",
    ):
        if input_repr == "ecole" and preprocess_mode != "postchunk":
            raise ValueError("input_repr='ecole' needs preprocess_mode='postchunk'")
        self.input_repr = input_repr
        self.y_bins = y_bins
        self.chunk_size = chunk_size
        self.original_seq_len = original_seq_len
        self.max_tokens = max_tokens
        self.include_extreme = include_extreme
        self.preprocess_mode = preprocess_mode
        self.new_seq_len = (
            self.max_tokens
            if self.preprocess_mode == "postchunk"
            else int(math.ceil(self.original_seq_len / self.chunk_size))
        )

        self.processed_data = []  # List of tuples: ((rds_tensor, extreme_features), metadata)
        self.stats = {
            "total_rows": 0,
            "kept_rows": 0,
            "skipped_empty": 0,
            "skipped_raw_too_long": 0,
            "skipped_postchunk_too_long": 0,
            "skipped_transform_none": 0,
        }

        raw_data = np.load(npy_file_path, allow_pickle=True)

        for row in raw_data:
            _, crs, start, end, rds_list, gt_label = row
            self.stats["total_rows"] += 1

            if not isinstance(rds_list, (list, np.ndarray)) or len(rds_list) == 0:
                self.stats["skipped_empty"] += 1
                continue

            if self.preprocess_mode == "legacy" and len(rds_list) > self.original_seq_len:
                self.stats["skipped_raw_too_long"] += 1
                continue

            raw_signal = np.asarray(rds_list, dtype=np.float32)
            if self.input_repr == "ecole":
                # ECOLE's input: raw per-position depth; targets longer than max_tokens are not predicted (filled)
                transformed_signal = ecole_positions(rds_list, self.max_tokens)
                if transformed_signal is None:
                    self.stats["skipped_raw_too_long"] += 1
                    continue
            else:
                transformed_signal = transform_exon(list(raw_signal), self.y_bins, self.chunk_size)
            if transformed_signal is None or len(transformed_signal) == 0:
                self.stats["skipped_transform_none"] += 1
                continue

            if self.preprocess_mode == "postchunk" and len(transformed_signal) > self.max_tokens:
                self.stats["skipped_postchunk_too_long"] += 1
                continue

            # Stats token from the raw read depth in both modes (same function as the cache writer).
            extreme_features = torch.zeros(4, dtype=torch.float32)
            if self.include_extreme:
                extreme_features = torch.from_numpy(raw_depth_stats(rds_list))

            padded_transformed_signal = pad_sequences(
                [transformed_signal], maxlen=self.new_seq_len, dtype=np.float32, padding="post", value=-1.0
            )[0]

            crs_int = chromosome_to_int(crs)
            metadata_for_tensor = np.array([0, 0, float(end), float(start), float(crs_int)], dtype=np.float32)
            rds_tensor = torch.from_numpy(np.concatenate([padded_transformed_signal, metadata_for_tensor])).float().unsqueeze(0)

            metadata_for_output = {
                "chr": crs,
                "start": int(start),
                "end": int(end),
                "ground_truth_label": gt_label,
            }

            self.processed_data.append(((rds_tensor, extreme_features), metadata_for_output))
            self.stats["kept_rows"] += 1

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        (rds_tensor, extreme_features), metadata = self.processed_data[idx]
        return (rds_tensor, extreme_features), metadata


# ----------------------------
# Model loading
# ----------------------------
def build_model_for_inference(
    model_variant: str,
    state_dict: OrderedDict,
    sequence_length: int,
    patch_size: int,
    depth: int,
    embed_dim: int,
    num_class: int,
    include_extreme: bool,
    tokenizer: str = "cnn",
    input_norm=None,
) -> nn.Module:
    if model_variant == "cnvcaller":
        model = CNVcaller(
            sequence_length=sequence_length,
            patch_size=patch_size,
            depth=depth,
            embed_dim=embed_dim,
            num_class=num_class,
            include_extreme=include_extreme,
            tokenizer=tokenizer,
            input_norm=input_norm,
        )
        return model

    if model_variant == "wes_encoder":
        base_channels = infer_wes_encoder_base_channels(state_dict)
        encoder = WES2WGSCNN(base_channels=base_channels, dropout=0.10)
        model = CNVcallerWithFrozenWESEncoder(
            sequence_length=sequence_length,
            patch_size=patch_size,
            depth=depth,
            embed_dim=embed_dim,
            num_class=num_class,
            include_extreme=include_extreme,
            wes_wgs_encoder=encoder,
        )
        return model

    raise ValueError(f"Unsupported model_variant: {model_variant}")



def load_model_for_inference(
    model_path: str,
    model_variant: str,
    sequence_length: int,
    patch_size: int,
    depth: int,
    embed_dim: int,
    num_class: int,
    include_extreme: bool,
    device: torch.device,
    tokenizer: str = "cnn",
    input_norm=None,
) -> nn.Module:
    checkpoint_obj = torch.load(model_path, map_location=device, weights_only=False)  # trusted: repo checkpoints or our own training outputs
    state_dict = extract_generic_state_dict(checkpoint_obj)

    ckpt_tokenizer = infer_tokenizer_from_state_dict(state_dict)
    if ckpt_tokenizer is not None and ckpt_tokenizer != tokenizer:
        raise RuntimeError(
            f"Checkpoint '{model_path}' has a {ckpt_tokenizer} tokenizer (rds_embedding_{ckpt_tokenizer}.*), "
            f"but --tokenizer {tokenizer} was requested."
        )

    resolved_model_variant = model_variant
    if model_variant == "auto":
        path_variant = infer_model_variant_from_checkpoint_path(model_path)
        state_variant = infer_model_variant_from_state_dict(state_dict)
        if path_variant is not None and path_variant != state_variant:
            raise RuntimeError(
                f"Checkpoint path implies model_variant='{path_variant}', but checkpoint keys imply '{state_variant}'. "
                f"Path: {model_path}"
            )
        resolved_model_variant = path_variant or state_variant

    model = build_model_for_inference(
        model_variant=resolved_model_variant,
        state_dict=state_dict,
        sequence_length=sequence_length,
        patch_size=patch_size,
        depth=depth,
        embed_dim=embed_dim,
        num_class=num_class,
        include_extreme=include_extreme,
        tokenizer=tokenizer,
        input_norm=input_norm,
    ).to(device)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{model_path}' as model_variant='{resolved_model_variant}'. "
            "Please make sure the checkpoint architecture matches the requested variant. "
            f"Original error: {exc}"
        ) from exc

    model.eval()
    return model, resolved_model_variant


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="WPCP prediction script")

    required_args = parser.add_argument_group("Required Arguments")
    opt_args = parser.add_argument_group("Optional Arguments")

    required_args.add_argument(
        "-i",
        "--input",
        help="Path to a .npy file OR a directory containing .npy files.",
        required=True,
    )
    required_args.add_argument("-m", "--model", help="Path to the trained WPCP model weights file (.pt).", required=True)
    required_args.add_argument("-o", "--output", help="Path to save output .csv files.", required=True)
    required_args.add_argument("-cs", "--chunk_size", help="Chunk size the model was trained with.", type=int, required=True)
    required_args.add_argument("-yb", "--y_bins", help="Number of Y-bins the model was trained with, or 'none'.", type=parse_y_bins, required=True)

    opt_args.add_argument("--include_extreme", action="store_true", help="Specify if the model was trained with the --include_extreme flag.")
    opt_args.add_argument("--tokenizer", choices=TOKENIZERS, default="cnn", help="Tokenizer the model was trained with (cnn or linear).")
    opt_args.add_argument(
        "--input_repr",
        choices=INPUT_REPRS,
        default="window",
        help="Input representation the model was trained with: window (default) or ecole (raw per-position depth).",
    )
    opt_args.add_argument(
        "--model_variant",
        type=str,
        choices=["auto", "cnvcaller", "wes_encoder"],
        default="auto",
        help="Checkpoint architecture to load. Use auto to infer from the checkpoint path/state dict.",
    )
    opt_args.add_argument("-bs", "--batch_size", help="Batch size for inference.", type=int, default=256)
    opt_args.add_argument("-g", "--gpu", help="Specify GPU ID.", required=False)
    opt_args.add_argument("--seed", type=int, default=0, help="Random seed (default 0). Inference is deterministic either way.")
    opt_args.add_argument("--num_workers", help="DataLoader num_workers.", type=int, default=4)
    opt_args.add_argument(
        "--preprocess_mode",
        choices=["legacy", "postchunk"],
        default="legacy",
        help="legacy filters raw length before chunking; postchunk chunks first, filters by --max_tokens, then pads.",
    )
    opt_args.add_argument("--original_seq_len", type=int, default=1000, help="Legacy raw RDS length limit before chunking.")
    opt_args.add_argument("--max_tokens", type=int, default=1000, help="Postchunk sequence length after chunking and padding.")

    args = parser.parse_args()
    if args.original_seq_len <= 0:
        parser.error("--original_seq_len must be > 0")
    if args.max_tokens <= 0:
        parser.error("--max_tokens must be > 0")

    # Device setup
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        message(f"Manual GPU selection: --gpu {args.gpu}")
    else:
        message("GPU selection managed by scheduler. Assuming device cuda:0 if available.")

    set_seed(args.seed)  # before any model or tensor is moved to the GPU
    message(f"Seed: {args.seed}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    message(f"Using device: {device}")

    os.makedirs(args.output, exist_ok=True)
    total_timer = Timer().start()

    # Model constants (must match training)
    if args.preprocess_mode == "postchunk":
        SEQUENCE_LENGTH = args.max_tokens
    else:
        SEQUENCE_LENGTH = int(math.ceil(args.original_seq_len / args.chunk_size))
    PATCH_SIZE, NO_LAYERS, FEATURE_SIZE, NUM_CLASS = 1, 3, 192, 3

    if args.input_repr == "ecole" and args.preprocess_mode != "postchunk":
        raise SystemExit("--input_repr ecole needs --preprocess_mode postchunk")
    settings = prediction_model_settings(args)
    checked = check_against_run_config(args.model, settings)
    message(f"Model settings: {settings}" + (f" (match {checked})" if checked else " (no run_config.json next to the checkpoint)"))
    input_norm = load_ecole_stats() if args.input_repr == "ecole" else None

    message(f"Loading model weights from: {args.model}")
    message(f"Requested model variant: {args.model_variant}")
    message(
        f"Preprocess mode: {args.preprocess_mode} | sequence_length={SEQUENCE_LENGTH} | "
        f"chunk_size={args.chunk_size} | y_bins={args.y_bins}"
    )
    model, resolved_model_variant = load_model_for_inference(
        model_path=args.model,
        model_variant=args.model_variant,
        sequence_length=SEQUENCE_LENGTH,
        patch_size=PATCH_SIZE,
        depth=NO_LAYERS,
        embed_dim=FEATURE_SIZE,
        num_class=NUM_CLASS,
        include_extreme=args.include_extreme,
        device=device,
        tokenizer=args.tokenizer,
        input_norm=input_norm,
    )
    message(f"Resolved model variant: {resolved_model_variant}")
    n_frozen = freeze_performer_projections(model)
    message(f"Model loaded successfully. Performer projections frozen in {n_frozen} attention modules (no redraw at inference).")
    write_json(
        os.path.join(args.output, "run_config.json"),
        {
            "script": "src/wpcp/predict.py",
            "args": vars(args),
            "seed": args.seed,
            "resolved_model_variant": resolved_model_variant,
            "model_settings": settings,
            "performer_modules_frozen": n_frozen,
            "run_info": run_info(),
            "started": datetime.datetime.now().isoformat(timespec="seconds"),
        },
    )
    per_sample_timing = []

    # Resolve input (.npy file OR folder)
    input_path = os.path.abspath(args.input)

    if os.path.isfile(input_path):
        if not input_path.endswith(".npy"):
            raise ValueError(f"--input is a file but not a .npy: {input_path}")
        npy_paths = [input_path]
    elif os.path.isdir(input_path):
        npy_paths = sorted(
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.endswith(".npy")
        )
        if len(npy_paths) == 0:
            message(f"No .npy files found in directory: {input_path}")
            return
    else:
        raise FileNotFoundError(f"--input path not found: {input_path}")

    # Inference
    for full_file_path in npy_paths:
        file_name = os.path.basename(full_file_path)
        sample_name = os.path.splitext(file_name)[0].split("_labeled_data.npy")[0]
        message(f"Processing sample: {sample_name} ({file_name})")
        sample_timer = Timer().start()

        dataset = RawPredictionDataset(
            npy_file_path=full_file_path,
            y_bins=args.y_bins,
            chunk_size=args.chunk_size,
            include_extreme=args.include_extreme,
            preprocess_mode=args.preprocess_mode,
            original_seq_len=args.original_seq_len,
            max_tokens=args.max_tokens,
            input_repr=args.input_repr,
        )

        if len(dataset) == 0:
            message(f"No valid exons found in {file_name}. Stats: {dataset.stats}. Skipping.")
            continue
        message(f"Dataset stats for {file_name}: {dataset.stats}")

        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

        all_results = []
        with torch.no_grad():
            for (data_tuple, metadata_batch) in tqdm(loader, desc=f"Predicting for {sample_name}", leave=False):
                rds_tensors, extreme_features = data_tuple
                rds_tensors = rds_tensors.to(device).float()
                extreme_features = extreme_features.to(device)

                real_mask = model.build_attention_mask(rds_tensors)
                logits = model(rds_tensors, extreme_features, real_mask)
                predicted = logits.argmax(dim=1).cpu().numpy()

                # metadata_batch is a dict of lists/tensors
                for i in range(len(predicted)):
                    all_results.append(
                        {
                            "chr": metadata_batch["chr"][i],
                            "start": int(metadata_batch["start"][i]),
                            "end": int(metadata_batch["end"][i]),
                            "predicted_label": int(predicted[i]),
                            "semi_ground_truth_label": metadata_batch["ground_truth_label"][i],
                        }
                    )

        output_df = pd.DataFrame(all_results)
        output_path = os.path.join(args.output, f"{sample_name}.csv")
        output_df.to_csv(output_path, index=False, header=True)
        per_sample_timing.append(
            {"sample": sample_name, "n_targets_predicted": len(all_results), "seconds": sample_timer.stop()}
        )
        message(f"Saved predictions for {sample_name} to {output_path} ({per_sample_timing[-1]['seconds']:.2f} s)")

    write_json(
        os.path.join(args.output, "timing_predict.json"),
        {
            "per_sample": per_sample_timing,
            "total_seconds": total_timer.stop(),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "gpu": gpu_name(),
            "model": os.path.abspath(args.model),
        },
    )
    message("Inference complete.")


if __name__ == "__main__":
    main()
