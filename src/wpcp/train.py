
"""
CNV training / fine-tuning script with a single downstream target architecture: CNVcaller.

Supported cases
---------------
1) Scratch training
   - do NOT pass --init_from
   - do NOT pass --model_variant
   - a fresh CNVcaller is trained from scratch

2) Fine-tune from a checkpoint saved from the same/original CNVcaller architecture
   - pass --init_from /path/to/checkpoint.pt
   - pass --model_variant same_arch
   - the checkpoint is loaded directly into CNVcaller (matching keys / shapes)

3) Fine-tune from a checkpoint saved from the CLIP tower architecture
   - pass --init_from /path/to/checkpoint.pt
   - pass --model_variant clip
   - the target model is STILL CNVcaller
   - shared weights are remapped from the CLIP tower into CNVcaller
   - CNVcaller-only parts stay freshly initialized (for example chromosome_token,
     positional embedding, and the final 192 -> 3 classifier layer)

4) Train CNVcaller with a frozen pretrained WES->WGS encoder prepended
   - pass --init_from /path/to/wes_wgs_encoder_checkpoint.pt
   - pass --model_variant wes_encoder
   - the checkpoint is loaded into the frozen front-end only
   - the downstream CNVcaller remains trainable and receives translated pooled RDS
     together with the original chromosome token inputs and raw-signal extreme stats

Design rule requested by the user
---------------------------------
- if --init_from is provided, --model_variant is required
- if --init_from is NOT provided, --model_variant must be omitted
"""

import os
import sys
import math
import argparse
import datetime
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset

from performer_pytorch import Performer
from features import STATS_LEN, raw_depth_stats, transform_exon, unpack_cached_example

_SRC_ROOT = str(Path(__file__).resolve().parents[1])  # repo src/, for the shared common.* modules
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)
from common.repro import dataloader_kwargs, gpu_name, run_info, seed_or_draw, set_seed  # noqa: E402
from common.timing import Timer, write_json  # noqa: E402

DEFAULT_CLASS_WEIGHTS = (1.0, 2.0, 2.0)  # label order: [NO-CALL, DUP, DEL]


# -----------------------------------------------------------------------------
# 1. Helper functions
# -----------------------------------------------------------------------------
def message(message_text: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\t WPCP:\t {message_text}")


def infer_checkpoint_prefix(init_from: Optional[str], model_variant: Optional[str]) -> str:
    if init_from is None:
        return 'no-pretrain'
    if model_variant == 'clip':
        return 'clipped'
    if model_variant == 'wes_encoder':
        return 'encoded'
    if model_variant == 'same_arch':
        return 'same-arch'
    raise ValueError(f"Unsupported checkpoint naming mode for model_variant={model_variant!r}")


def default_config_tag(chunk_size: int, y_bins: int, input_format: str, max_tokens: int) -> str:
    base_tag = f"{chunk_size}x{y_bins}y"
    if input_format == "postchunk_cached":
        return f"postchunk{max_tokens}_{base_tag}"
    return base_tag


def build_epoch_checkpoint_path(output_dir: str, prefix: str, config_tag: str, epoch_number: int) -> str:
    checkpoint_name = f"{prefix}_{config_tag}{epoch_number}ep.pt"
    return os.path.join(output_dir, checkpoint_name)


def pad_sequences(sequences, maxlen, dtype=np.float32, padding='post', value=-1.0):
    """
    Minimal local sequence-padding helper.
    Only implements what is used here: fixed maxlen and post-padding.
    """
    out = np.full((len(sequences), maxlen), value, dtype=dtype)
    for i, seq in enumerate(sequences):
        if seq is None:
            continue
        arr = np.asarray(seq, dtype=dtype)
        length = min(arr.shape[0], maxlen)
        if length > 0:
            if padding == 'post':
                out[i, :length] = arr[:length]
            else:
                out[i, -length:] = arr[:length]
    return out


def calculate_metrics(tp_nocall, tp_plus_fp_nocall, tp_duplication, tp_plus_fp_duplication,
                      tp_deletion, tp_plus_fp_deletion, tp_plus_fn_nocall, tp_plus_fn_duplication,
                      tp_plus_fn_deletion):
    nocall_prec = tp_nocall / (tp_plus_fp_nocall + 1e-15)
    dup_prec = tp_duplication / (tp_plus_fp_duplication + 1e-15)
    del_prec = tp_deletion / (tp_plus_fp_deletion + 1e-15)
    nocall_recall = tp_nocall / (tp_plus_fn_nocall + 1e-15)
    dup_recall = tp_duplication / (tp_plus_fn_duplication + 1e-15)
    del_recall = tp_deletion / (tp_plus_fn_deletion + 1e-15)
    return nocall_prec, dup_prec, del_prec, nocall_recall, dup_recall, del_recall


# -----------------------------------------------------------------------------
# 2. Target architecture: CNVcaller, optionally with a frozen WES->WGS front-end
# -----------------------------------------------------------------------------
class PositionalEmbedding(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        inv_freq = 1.0 / (1000000000 ** (torch.arange(0, channels, 2).float() / channels))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, tensor, chrms, strt, ends):
        sequence_length_with_token = tensor.shape[1]
        pos = torch.stack([
            torch.linspace(s.item(), e.item(), sequence_length_with_token, device=tensor.device)
            for s, e in zip(strt, ends)
        ])
        sin_inp = torch.einsum("bi,j->bij", pos, self.inv_freq)
        emb = torch.cat((sin_inp.sin(), sin_inp.cos()), dim=-1)
        return emb


class CNVcaller(nn.Module):
    """
    Original CNVcaller training architecture.

    This is the ONLY architecture instantiated by this script in all three cases:
    - scratch
    - same_arch fine-tune
    - clip-to-CNVcaller fine-tune
    """

    def __init__(self, sequence_length, patch_size, depth, embed_dim, num_class, include_extreme, channels=1):
        super().__init__()
        self.sequence_length = sequence_length
        self.include_extreme = include_extreme

        self.pos_emb = PositionalEmbedding(embed_dim)

        self.rds_embedding_cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(in_channels=128, out_channels=embed_dim, kernel_size=1),
        )

        if self.include_extreme:
            self.extreme_to_embedding = nn.Linear(4, embed_dim)

        self.chromosome_token = nn.Parameter(torch.randn(1, 24, embed_dim))
        self.to_cls_token = nn.Identity()
        self.attention = Performer(dim=embed_dim, depth=depth, heads=8)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        self.mlp_head2 = nn.Linear(embed_dim, num_class)

    def build_attention_mask(self, rds_tensors: torch.Tensor) -> torch.Tensor:
        rds_mask = (rds_tensors[:, 0, :self.sequence_length] != -1.0)
        batch_size = rds_tensors.size(0)
        device = rds_tensors.device

        if self.include_extreme:
            special_tokens_mask = torch.ones(batch_size, 2, dtype=torch.bool, device=device)
            return torch.cat([special_tokens_mask, rds_mask], dim=1)

        special_token_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
        return torch.cat([special_token_mask, rds_mask], dim=1)

    def forward_from_processed_signal(self, exon_signal, chrs, strt, ends, extreme_features, mask):
        rds_mask = exon_signal[:, 0, :] != -1.0
        cleaned_exon_signal = torch.where(
            rds_mask.unsqueeze(1),
            exon_signal,
            torch.zeros_like(exon_signal),
        )

        x_rds_embedded = self.rds_embedding_cnn(cleaned_exon_signal)
        x_rds = x_rds_embedded.transpose(1, 2)
        x_rds = x_rds * rds_mask.unsqueeze(-1).to(dtype=x_rds.dtype)

        chr_indices = (chrs.round().long() - 1).clamp(0, self.chromosome_token.size(1) - 1)
        crs = self.chromosome_token[0, chr_indices, :].unsqueeze(1)

        if self.include_extreme:
            x_extreme = self.extreme_to_embedding(extreme_features).unsqueeze(1)
            x = torch.cat((crs, x_extreme, x_rds), dim=1)
        else:
            x = torch.cat((crs, x_rds), dim=1)

        x = x + self.pos_emb(x, chrs, strt.unsqueeze(1), ends.unsqueeze(1))
        x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        x = self.attention(x, mask=mask)
        x = self.to_cls_token(x[:, 0])
        y = self.mlp_head(x)
        z = self.mlp_head2(y)
        return z

    def forward(self, exon, extreme_features, mask):
        chrs = exon[:, 0, -1]
        strt = exon[:, 0, -2]
        ends = exon[:, 0, -3]

        exon_signal = exon[:, :, :self.sequence_length]
        return self.forward_from_processed_signal(exon_signal, chrs, strt, ends, extreme_features, mask)


class ResidualBlock(nn.Module):
    """Residual 1D CNN block reused from the WES->WGS pretraining architecture."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, dropout: float = 0.10):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.act1 = nn.ReLU(inplace=True)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.act2 = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(dropout)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.conv1(x)
        out = self.act1(out)
        out = self.drop1(out)
        out = self.conv2(out)
        out = self.drop2(out)
        out = out + residual
        out = self.act2(out)
        return out


class WES2WGSCNN(nn.Module):
    """Frozen pretrained front-end that translates pooled WES RDS into pooled pseudo-WGS RDS."""

    def __init__(self, base_channels: int = 32, dropout: float = 0.10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(base_channels, base_channels, kernel_size=5, dropout=dropout),
            ResidualBlock(base_channels, base_channels * 2, kernel_size=5, dropout=dropout),
            ResidualBlock(base_channels * 2, base_channels * 2, kernel_size=5, dropout=dropout),
            ResidualBlock(base_channels * 2, base_channels, kernel_size=5, dropout=dropout),
        )
        self.head = nn.Conv1d(base_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L], mask: [B, L] where 1 marks valid pooled positions.
        x_signal = torch.where(mask > 0, x, torch.zeros_like(x))
        inp = torch.stack([x_signal, mask], dim=1)
        out = self.stem(inp)
        out = self.blocks(out)
        out = self.head(out).squeeze(1)
        return out


class CNVcallerWithFrozenWESEncoder(CNVcaller):
    """CNVcaller preceded by a frozen WES->WGS translator on the pooled RDS signal."""

    def __init__(self, *args, wes_wgs_encoder: nn.Module, **kwargs):
        super().__init__(*args, **kwargs)
        self.wes_wgs_encoder = wes_wgs_encoder
        self._freeze_wes_encoder()

    def _freeze_wes_encoder(self) -> None:
        self.wes_wgs_encoder.eval()
        for param in self.wes_wgs_encoder.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the frozen translation front-end deterministic even while the downstream
        # CNVcaller is in train mode.
        self.wes_wgs_encoder.eval()
        return self

    def translate_exon_signal(self, exon_signal: torch.Tensor) -> torch.Tensor:
        # exon_signal: [B, 1, L]
        pooled_signal = exon_signal[:, 0, :]
        pooled_mask = (pooled_signal != -1.0)
        with torch.no_grad():
            translated_signal = self.wes_wgs_encoder(pooled_signal, pooled_mask.float())
        translated_signal = torch.where(
            pooled_mask,
            translated_signal,
            torch.full_like(translated_signal, -1.0),
        )
        return translated_signal.unsqueeze(1)

    def forward(self, exon, extreme_features, mask):
        chrs = exon[:, 0, -1]
        strt = exon[:, 0, -2]
        ends = exon[:, 0, -3]

        original_signal = exon[:, :, :self.sequence_length]
        translated_signal = self.translate_exon_signal(original_signal)
        return self.forward_from_processed_signal(translated_signal, chrs, strt, ends, extreme_features, mask)


# -----------------------------------------------------------------------------
# 3. Dataset
# -----------------------------------------------------------------------------
class DynamicTransformDataset(Dataset):
    def __init__(self, root_dir, y_bins, chunk_size, include_extreme, original_seq_len=1000):
        self.root_dir = root_dir
        self.y_bins = y_bins
        self.chunk_size = chunk_size
        self.original_seq_len = original_seq_len
        self.include_extreme = include_extreme
        self.new_seq_len = int(math.ceil(self.original_seq_len / self.chunk_size))

        self.classes = ["nocall", "duplication", "deletion"]
        self.class_to_idx = {"nocall": 0, "duplication": 1, "deletion": 2}
        self.samples = self._build_samples()

        if len(self.samples) == 0:
            raise ValueError(f"No .npy samples found under {self.root_dir}")

    def _build_samples(self):
        samples = []
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                raise ValueError(f"Expected class directory not found: {class_dir}")

            for dirpath, _, filenames in os.walk(class_dir):
                for filename in sorted(filenames):
                    if filename.endswith('.npy'):
                        path = os.path.join(dirpath, filename)
                        samples.append((path, self.class_to_idx[class_name]))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        base_data = np.load(filepath, allow_pickle=True)

        raw_signal_padded = base_data[0, :self.original_seq_len]
        metadata = base_data[0, -5:]
        raw_signal = raw_signal_padded[raw_signal_padded != -1.0]

        extreme_features = torch.zeros(4, dtype=torch.float32)
        if len(raw_signal) > 0:
            if self.include_extreme:
                extreme_features = torch.from_numpy(raw_depth_stats(raw_signal))

            transformed_signal = transform_exon(list(raw_signal), self.y_bins, self.chunk_size)
        else:
            transformed_signal = []

        padded_transformed_signal = pad_sequences(
            [transformed_signal],
            maxlen=self.new_seq_len,
            dtype=np.float32,
            padding='post',
            value=-1.0,
        )[0]

        rds_tensor = torch.from_numpy(np.concatenate([padded_transformed_signal, metadata])).float().unsqueeze(0)
        return (rds_tensor, extreme_features), label


class PostChunkCachedDataset(Dataset):
    """
    Dataset for postchunk cached arrays (cache_format postchunk_rawstats_v2, see features.py).

    Each cached item is one row of width max_tokens + 9:
      [postchunk tokens padded to max_tokens with -1 | raw_min, raw_max, raw_mean, raw_var | 0, 0, end, start, chr_int]

    The four stats are computed from the raw read depth of the target when the cache is written.
    __getitem__ returns ((rds_tensor, extreme_features), label) where rds_tensor has shape
    (1, max_tokens + 5) = tokens followed by the 5 metadata values (unchanged model input), and
    extreme_features are the stored raw-depth stats (zeros without --include_extreme).
    Old caches without stats (width max_tokens + 5) raise a clear error.
    """

    def __init__(self, root_dir, max_tokens, include_extreme):
        self.root_dir = root_dir
        self.max_tokens = max_tokens
        self.include_extreme = include_extreme

        self.classes = ["nocall", "duplication", "deletion"]
        self.class_to_idx = {"nocall": 0, "duplication": 1, "deletion": 2}
        self.samples = self._build_samples()

        if len(self.samples) == 0:
            raise ValueError(f"No .npy samples found under {self.root_dir}")

    def _build_samples(self):
        samples = []
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                raise ValueError(f"Expected class directory not found: {class_dir}")

            for dirpath, _, filenames in os.walk(class_dir):
                for filename in sorted(filenames):
                    if filename.endswith('.npy'):
                        path = os.path.join(dirpath, filename)
                        samples.append((path, self.class_to_idx[class_name]))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        base_data = np.load(filepath, allow_pickle=True)
        padded_signal, stats, metadata = unpack_cached_example(base_data, self.max_tokens, source=filepath)

        if self.include_extreme:
            extreme_features = torch.from_numpy(np.array(stats, dtype=np.float32))
        else:
            extreme_features = torch.zeros(STATS_LEN, dtype=torch.float32)

        rds_tensor = torch.from_numpy(np.concatenate([padded_signal, metadata])).float().unsqueeze(0)
        return (rds_tensor, extreme_features), label


# -----------------------------------------------------------------------------
# 4. Checkpoint extraction / remapping
# -----------------------------------------------------------------------------
WRAPPER_PREFIXES = ('module.', '_orig_mod.', 'model.')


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
    """
    Extract a tensor-only state_dict from common checkpoint layouts.
    """
    if isinstance(checkpoint_obj, nn.Module):
        return _normalize_state_dict_keys(_to_tensor_state_dict(checkpoint_obj.state_dict()))

    if _is_tensor_state_dict(checkpoint_obj):
        return _normalize_state_dict_keys(_to_tensor_state_dict(checkpoint_obj))

    if isinstance(checkpoint_obj, (dict, OrderedDict)):
        preferred_keys = [
            'state_dict', 'model_state_dict', 'model', 'weights', 'net', 'network', 'module'
        ]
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


def extract_clip_tower_state_dict(checkpoint_obj) -> OrderedDict:
    """
    Extract the CLIP tower weights.

    Supported inputs:
    - raw tower checkpoint with keys like signal_embed.* / performer.* / proj.*
    - full CLIP checkpoint with flat keys like visual.signal_embed.* / text.signal_embed.*
    - nested checkpoint dicts containing a tower or a flat state_dict

    Preference order when both towers exist:
    - visual (assumed WES tower)
    - text
    """
    if isinstance(checkpoint_obj, (dict, OrderedDict)):
        for tower_name in ('visual', 'text'):
            if tower_name in checkpoint_obj:
                try:
                    nested_state = extract_generic_state_dict(checkpoint_obj[tower_name])
                    if _looks_like_clip_tower_state(nested_state):
                        return nested_state
                except (TypeError, ValueError):
                    pass

    flat_state = extract_generic_state_dict(checkpoint_obj)

    if _looks_like_clip_tower_state(flat_state):
        return flat_state

    for tower_name in ('visual', 'text'):
        subset = _extract_prefixed_tower(flat_state, tower_name)
        if subset is not None:
            return subset

    raise ValueError(
        "Could not find CLIP tower weights. Expected tower keys like signal_embed.*, "
        "or prefixed keys like visual.signal_embed.* / text.signal_embed.*."
    )


def _looks_like_clip_tower_state(state_dict: OrderedDict) -> bool:
    clip_roots = ('signal_embed.', 'stats_to_token.', 'performer.', 'proj.')
    return any(k.startswith(clip_roots) for k in state_dict.keys())


def _extract_prefixed_tower(state_dict: OrderedDict, tower_name: str) -> Optional[OrderedDict]:
    """
    Extract a tower from a flat state dict, even if keys contain a namespace before
    the tower name, e.g. clip.visual.signal_embed.*
    """
    marker = f"{tower_name}."
    subset = OrderedDict()

    for key, value in state_dict.items():
        idx = key.find(marker)
        if idx != -1:
            stripped_key = key[idx + len(marker):]
            subset[stripped_key] = value

    if subset and _looks_like_clip_tower_state(subset):
        return subset
    return None


def remap_clip_tower_to_cnvcaller(clip_state: OrderedDict) -> Tuple[OrderedDict, Dict[str, int]]:
    """
    Remap shared CLIP tower weights into the CNVcaller state_dict namespace.

    The target model remains CNVcaller. The remap intentionally transfers only the
    overlapping parts:
      signal_embed.*            -> rds_embedding_cnn.*
      stats_to_token.*          -> extreme_to_embedding.*
      performer.layers.*        -> attention.net.layers.*
      proj.0.*                  -> mlp_head.0.*    (LayerNorm)
      proj.1.*                  -> mlp_head.1.*    (192 -> 192 Linear)

    Intentionally NOT transferred:
      performer.norm.*          (no direct counterpart in CNVcaller)
      proj.3.*                  (192 -> 192 in CLIP, but CNVcaller needs 192 -> 3)
      chromosome_token.*        (CNVcaller-only, fresh init)
      pos_emb.*                 (CNVcaller-only, fresh init)
      mlp_head2.*               (CNVcaller-only final classifier, fresh init)
    """
    mapped = OrderedDict()
    stats = {
        'signal_embed': 0,
        'stats_to_token': 0,
        'performer_layers': 0,
        'proj_norm': 0,
        'proj_linear1': 0,
        'skipped_performer_norm': 0,
        'skipped_proj_final_linear': 0,
        'skipped_other': 0,
    }

    for key, value in clip_state.items():
        target_key = None

        if key.startswith('signal_embed.'):
            target_key = 'rds_embedding_cnn.' + key[len('signal_embed.'):]
            stats['signal_embed'] += 1

        elif key.startswith('stats_to_token.'):
            target_key = 'extreme_to_embedding.' + key[len('stats_to_token.'):]
            stats['stats_to_token'] += 1

        elif key.startswith('performer.layers.'):
            suffix = key[len('performer.layers.'):]
            target_key = 'attention.net.layers.' + suffix
            target_key = target_key.replace('.fn.net.0.', '.fn.fn.w1.')
            target_key = target_key.replace('.fn.net.3.', '.fn.fn.w2.')
            stats['performer_layers'] += 1

        elif key.startswith('performer.norm.'):
            stats['skipped_performer_norm'] += 1
            continue

        elif key.startswith('proj.0.'):
            target_key = 'mlp_head.0.' + key[len('proj.0.'):]
            stats['proj_norm'] += 1

        elif key.startswith('proj.1.'):
            target_key = 'mlp_head.1.' + key[len('proj.1.'):]
            stats['proj_linear1'] += 1

        elif key.startswith('proj.3.'):
            stats['skipped_proj_final_linear'] += 1
            continue

        else:
            stats['skipped_other'] += 1
            continue

        mapped[target_key] = value

    return mapped, stats


def load_matching_state_dict(model: nn.Module, incoming_state: OrderedDict, label: str) -> Dict[str, object]:
    """
    Load all checkpoint tensors whose keys and shapes match the target model.
    Non-matching tensors are skipped.
    """
    model_state = model.state_dict()
    matched = OrderedDict()
    shape_mismatches = []
    unexpected = []

    for key, value in incoming_state.items():
        if key not in model_state:
            unexpected.append(key)
            continue
        if tuple(model_state[key].shape) != tuple(value.shape):
            shape_mismatches.append((key, tuple(value.shape), tuple(model_state[key].shape)))
            continue
        matched[key] = value

    model_state.update(matched)
    model.load_state_dict(model_state)

    missing = [key for key in model_state.keys() if key not in matched]

    message(
        f"{label}: loaded {len(matched)} tensors | "
        f"shape mismatches: {len(shape_mismatches)} | "
        f"checkpoint tensors without target match: {len(unexpected)} | "
        f"target tensors kept at fresh/init value: {len(missing)}"
    )

    if shape_mismatches:
        preview = '; '.join([
            f"{k}: ckpt {src} vs model {dst}"
            for k, src, dst in shape_mismatches[:8]
        ])
        message(f"{label}: first shape mismatches -> {preview}")

    if unexpected:
        preview = ', '.join(unexpected[:8])
        message(f"{label}: first unmatched checkpoint keys -> {preview}")

    return {
        'loaded': list(matched.keys()),
        'shape_mismatches': shape_mismatches,
        'unexpected': unexpected,
        'missing': missing,
    }


def initialize_from_same_arch(model: nn.Module, checkpoint_path: str) -> Dict[str, object]:
    checkpoint_obj = torch.load(checkpoint_path, map_location='cpu', weights_only=False)  # trusted: repo checkpoints or our own training outputs
    state_dict = extract_generic_state_dict(checkpoint_obj)
    return load_matching_state_dict(model, state_dict, label='same_arch init')


def initialize_from_clip(model: nn.Module, checkpoint_path: str) -> Dict[str, object]:
    checkpoint_obj = torch.load(checkpoint_path, map_location='cpu', weights_only=False)  # trusted: repo checkpoints or our own training outputs
    clip_state = extract_clip_tower_state_dict(checkpoint_obj)
    mapped_state, remap_stats = remap_clip_tower_to_cnvcaller(clip_state)

    message(
        "clip remap summary: "
        f"signal_embed={remap_stats['signal_embed']}, "
        f"stats_to_token={remap_stats['stats_to_token']}, "
        f"performer_layers={remap_stats['performer_layers']}, "
        f"proj_norm={remap_stats['proj_norm']}, "
        f"proj_linear1={remap_stats['proj_linear1']}, "
        f"skipped_performer_norm={remap_stats['skipped_performer_norm']}, "
        f"skipped_proj_final_linear={remap_stats['skipped_proj_final_linear']}"
    )

    return load_matching_state_dict(model, mapped_state, label='clip init -> CNVcaller')


def infer_wes_encoder_hparams(checkpoint_obj, state_dict: OrderedDict) -> Tuple[int, float]:
    base_channels = None
    dropout = 0.10

    if isinstance(checkpoint_obj, (dict, OrderedDict)):
        ckpt_args = checkpoint_obj.get('args')
        if isinstance(ckpt_args, dict):
            if ckpt_args.get('base_channels') is not None:
                base_channels = int(ckpt_args['base_channels'])
            if ckpt_args.get('dropout') is not None:
                dropout = float(ckpt_args['dropout'])

    if base_channels is None:
        stem_weight = state_dict.get('stem.0.weight')
        if stem_weight is None or stem_weight.ndim != 3:
            raise ValueError(
                'Could not infer WES encoder base_channels from checkpoint. '
                'Expected a WES->WGS checkpoint with key stem.0.weight.'
            )
        base_channels = int(stem_weight.shape[0])

    return base_channels, dropout


def load_frozen_wes_encoder(checkpoint_path: str) -> Tuple[WES2WGSCNN, Dict[str, object]]:
    checkpoint_obj = torch.load(checkpoint_path, map_location='cpu', weights_only=False)  # trusted: repo checkpoints or our own training outputs
    state_dict = extract_generic_state_dict(checkpoint_obj)
    base_channels, dropout = infer_wes_encoder_hparams(checkpoint_obj, state_dict)

    encoder = WES2WGSCNN(base_channels=base_channels, dropout=dropout)
    try:
        incompatible = encoder.load_state_dict(state_dict, strict=False)
    except RuntimeError as exc:
        raise RuntimeError(
            f'Failed to load WES->WGS encoder checkpoint from {checkpoint_path}. '
            f'Please make sure this is a checkpoint from train_wes_to_wgs.py. Original error: {exc}'
        ) from exc

    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise ValueError(
            'Checkpoint does not match the expected WES->WGS encoder structure. '
            f'Missing keys: {missing[:10]}; unexpected keys: {unexpected[:10]}'
        )

    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()

    info = {
        'base_channels': base_channels,
        'dropout': dropout,
        'checkpoint_path': checkpoint_path,
    }
    message(
        f"wes_encoder init: loaded frozen WES->WGS encoder from {checkpoint_path} "
        f"(base_channels={base_channels}, dropout={dropout})"
    )
    return encoder, info


# -----------------------------------------------------------------------------
# 5. Training
# -----------------------------------------------------------------------------
def train_func(epoch, trainloader, model, optimizer, celoss, device):
    model.train()
    train_loss = 0.0
    train_acc = 0

    tp_tn_fp_fn = 0
    tp_nocall = 0
    tp_duplication = 0
    tp_deletion = 0
    tp_plus_fp_nocall = 0
    tp_plus_fp_duplication = 0
    tp_plus_fp_deletion = 0
    tp_plus_fn_nocall = 0
    tp_plus_fn_duplication = 0
    tp_plus_fn_deletion = 0

    progress_bar = tqdm(trainloader, desc=f"Epoch {epoch + 1}", leave=False)

    for data_tuple, labels in progress_bar:
        rds_tensors, extreme_features = data_tuple

        optimizer.zero_grad()
        labels = labels.long()
        rds_tensors = rds_tensors.to(device).float()
        extreme_features = extreme_features.to(device)
        labels = labels.to(device)

        real_mask = model.build_attention_mask(rds_tensors)
        output = model(rds_tensors, extreme_features, real_mask)
        log_outputs = torch.log_softmax(output.float(), dim=1)
        loss = celoss(log_outputs, labels)
        train_loss += loss.item() * labels.size(0)

        loss.backward()
        optimizer.step()

        _, predicted = torch.max(output.data, 1)
        tp_nocall += (torch.logical_and(predicted == labels, predicted == 0)).sum().item()
        tp_duplication += (torch.logical_and(predicted == labels, predicted == 1)).sum().item()
        tp_deletion += (torch.logical_and(predicted == labels, predicted == 2)).sum().item()
        train_acc += (predicted == labels).sum().item()
        tp_plus_fp_nocall += (predicted == 0).sum().item()
        tp_plus_fp_duplication += (predicted == 1).sum().item()
        tp_plus_fp_deletion += (predicted == 2).sum().item()
        tp_plus_fn_nocall += (labels == 0).sum().item()
        tp_plus_fn_duplication += (labels == 1).sum().item()
        tp_plus_fn_deletion += (labels == 2).sum().item()
        tp_tn_fp_fn += labels.size(0)

        progress_bar.set_description(f"Epoch {epoch + 1} [Loss: {(train_loss / tp_tn_fp_fn):.4f}]")

    nocall_prec, dup_prec, del_prec, nocall_recall, dup_recall, del_recall = calculate_metrics(
        tp_nocall,
        tp_plus_fp_nocall,
        tp_duplication,
        tp_plus_fp_duplication,
        tp_deletion,
        tp_plus_fp_deletion,
        tp_plus_fn_nocall,
        tp_plus_fn_duplication,
        tp_plus_fn_deletion,
    )

    avg_loss = train_loss / tp_tn_fp_fn
    avg_acc = train_acc / tp_tn_fp_fn
    return avg_loss, avg_acc, nocall_prec, dup_prec, del_prec, nocall_recall, dup_recall, del_recall


# -----------------------------------------------------------------------------
# 6. Main
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="WPCP training / fine-tuning script")
    required_args = parser.add_argument_group('Required Arguments')
    opt_args = parser.add_argument_group('Optional Arguments')

    required_args.add_argument('-i', '--input', help='Path to the BASE preprocessed training dataset.', required=True)
    required_args.add_argument('-o', '--output', help='Path to save output model weights.', required=True)
    required_args.add_argument('-bs', '--batch_size', help='Batch size for training.', type=int, required=True)
    required_args.add_argument('-e', '--epochs', help='Number of training epochs.', type=int, required=True)
    required_args.add_argument('-lr', '--learning_rate', help='Learning rate for training.', type=float, required=True)
    required_args.add_argument('-cs', '--chunk_size', help='Number of points to merge on the X-axis.', type=int, required=True)
    required_args.add_argument('-yb', '--y_bins', help='Number of bins for Y-axis quantization.', type=int, required=True)

    opt_args.add_argument(
        '--include_extreme',
        action='store_true',
        help='If set, add the stats token [min, max, mean, var] of the raw read depth of each target '
             '(both input formats; postchunk caches store these stats, cache_format postchunk_rawstats_v2).',
    )
    opt_args.add_argument('--num_workers', type=int, default=4, help='Number of DataLoader worker processes.')
    opt_args.add_argument(
        '--input_format',
        choices=['legacy_cached', 'postchunk_cached'],
        default='legacy_cached',
        help='legacy_cached filters raw length before chunking; postchunk_cached expects precomputed postchunk padded arrays.',
    )
    opt_args.add_argument('--original_seq_len', type=int, default=1000, help='Legacy raw RDS length limit before chunking.')
    opt_args.add_argument('--max_tokens', type=int, default=1000, help='Postchunk sequence length after chunking and padding.')
    opt_args.add_argument('--config_tag', type=str, default=None, help='Checkpoint config tag used in per-epoch checkpoint names.')
    opt_args.add_argument('-g', '--gpu', help='Specify GPU ID.', required=False)
    opt_args.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed (weights, shuffling, Performer features). Default: draw one; it is logged and saved in run_config.json.',
    )
    opt_args.add_argument('--init_from', type=str, default=None, help='Optional checkpoint to initialize from.')
    opt_args.add_argument(
        '--model_variant',
        type=str,
        choices=['same_arch', 'clip', 'wes_encoder'],
        default=None,
        help='Required only when --init_from is provided. Use same_arch for CNVcaller checkpoints, clip for CLIP tower checkpoints, or wes_encoder for a frozen pretrained WES->WGS front-end.',
    )

    args = parser.parse_args()

    if args.init_from and not args.model_variant:
        parser.error('--model_variant is required when --init_from is provided.')
    if (not args.init_from) and args.model_variant:
        parser.error('--model_variant must be omitted when --init_from is not provided.')
    if args.init_from and not os.path.isfile(args.init_from):
        parser.error(f'Checkpoint not found: {args.init_from}')
    if args.num_workers < 0:
        parser.error('--num_workers must be >= 0')
    if args.original_seq_len <= 0:
        parser.error('--original_seq_len must be > 0')
    if args.max_tokens <= 0:
        parser.error('--max_tokens must be > 0')

    return args


if __name__ == "__main__":
    args = parse_args()
    seed = seed_or_draw(args.seed)
    message(f"Seed: {seed}" + (" (drawn; pass --seed to repeat this run)" if args.seed is None else ""))

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
        message(f"Manual GPU selection: --gpu {args.gpu}")
    else:
        message("GPU selection managed externally. Assuming device cuda:0 if CUDA is available.")

    set_seed(seed)  # before any model or tensor is moved to the GPU
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    message(f"Using device: {device}")
    os.makedirs(args.output, exist_ok=True)
    checkpoint_prefix = infer_checkpoint_prefix(args.init_from, args.model_variant)
    config_tag = args.config_tag or default_config_tag(
        args.chunk_size,
        args.y_bins,
        args.input_format,
        args.max_tokens,
    )
    message(
        f"Checkpoint naming pattern: {checkpoint_prefix}_{config_tag}<N>ep.pt"
    )
    write_json(
        os.path.join(args.output, 'run_config.json'),
        {
            'script': 'src/wpcp/train.py',
            'args': vars(args),
            'seed': seed,
            'config_tag': config_tag,
            'class_weights': list(DEFAULT_CLASS_WEIGHTS),
            'run_info': run_info(),
            'started': datetime.datetime.now().isoformat(timespec='seconds'),
        },
    )

    if args.input_format == 'postchunk_cached':
        SEQUENCE_LENGTH = args.max_tokens
    else:
        SEQUENCE_LENGTH = int(math.ceil(args.original_seq_len / args.chunk_size))
    PATCH_SIZE = 1
    NO_LAYERS = 3
    FEATURE_SIZE = 192
    NUM_CLASS = 3

    if args.input_format == 'postchunk_cached':
        dataset = PostChunkCachedDataset(
            args.input,
            max_tokens=args.max_tokens,
            include_extreme=args.include_extreme,
        )
    else:
        dataset = DynamicTransformDataset(
            args.input,
            y_bins=args.y_bins,
            chunk_size=args.chunk_size,
            include_extreme=args.include_extreme,
            original_seq_len=args.original_seq_len,
        )
    loader_kwargs = {
        'batch_size': args.batch_size,
        'shuffle': True,
        'num_workers': args.num_workers,
        **dataloader_kwargs(seed),
    }
    train_loader = DataLoader(dataset, **loader_kwargs)
    message(
        f"Dataset loaded. Samples: {len(dataset)} | input_format={args.input_format} | "
        f"sequence_length={SEQUENCE_LENGTH} | config_tag={config_tag}"
    )

    if args.model_variant == 'wes_encoder':
        message(f'Initialization mode: wes_encoder -> CNVcaller from {args.init_from}')
        frozen_encoder, encoder_info = load_frozen_wes_encoder(args.init_from)
        model = CNVcallerWithFrozenWESEncoder(
            SEQUENCE_LENGTH,
            PATCH_SIZE,
            NO_LAYERS,
            FEATURE_SIZE,
            NUM_CLASS,
            include_extreme=args.include_extreme,
            wes_wgs_encoder=frozen_encoder,
        ).to(device)
        message(
            f"Model initialized as CNVcaller with frozen WES->WGS encoder. "
            f"RDS sequence length: {SEQUENCE_LENGTH}. Including extreme features: {args.include_extreme}. "
            f"Encoder checkpoint: {encoder_info['checkpoint_path']}"
        )
    else:
        model = CNVcaller(
            SEQUENCE_LENGTH,
            PATCH_SIZE,
            NO_LAYERS,
            FEATURE_SIZE,
            NUM_CLASS,
            include_extreme=args.include_extreme,
        ).to(device)
        message(
            f"Model initialized as CNVcaller. RDS sequence length: {SEQUENCE_LENGTH}. "
            f"Including extreme features: {args.include_extreme}"
        )

        if args.init_from is None:
            message('Initialization mode: scratch (fresh CNVcaller).')
        elif args.model_variant == 'same_arch':
            message(f'Initialization mode: same_arch from {args.init_from}')
            initialize_from_same_arch(model, args.init_from)
        elif args.model_variant == 'clip':
            message(f'Initialization mode: clip -> CNVcaller from {args.init_from}')
            initialize_from_clip(model, args.init_from)
        else:
            raise ValueError(f"Unsupported model_variant: {args.model_variant}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    message(
        f"Trainable parameter tensors: {len(trainable_params)} | "
        f"Frozen parameter count: {frozen_params}"
    )

    optimizer = torch.optim.Adam(trainable_params, lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    class_weights = torch.tensor(DEFAULT_CLASS_WEIGHTS, dtype=torch.float32, device=device)
    message(
        'Loss: weighted NLLLoss with fixed label-order weights '
        f'[NO-CALL,DUP,DEL]={class_weights.detach().cpu().tolist()}'
    )
    celoss = nn.NLLLoss(weight=class_weights)

    message('Starting training...')
    total_timer = Timer().start()
    epoch_seconds = []
    for epoch in range(args.epochs):
        epoch_timer = Timer().start()
        train_loss, train_acc, nocall_prec, dup_prec, del_prec, nocall_recall, dup_recall, del_recall = train_func(
            epoch,
            train_loader,
            model,
            optimizer,
            celoss,
            device,
        )
        scheduler.step()

        checkpoint_path = build_epoch_checkpoint_path(
            args.output,
            checkpoint_prefix,
            config_tag,
            epoch + 1,
        )
        torch.save(model.state_dict(), checkpoint_path)
        epoch_seconds.append(epoch_timer.stop())
        write_json(
            os.path.join(args.output, 'timing_train.json'),
            {
                'epoch_seconds': epoch_seconds,
                'total_seconds': total_timer.seconds,
                'samples_per_epoch': len(dataset),
                'epochs_completed': epoch + 1,
                'epochs_requested': args.epochs,
                'gpu': gpu_name(),
                'seed': seed,
            },
        )

        message(f"Epoch: {epoch + 1} complete. Checkpoint saved to {checkpoint_path}")
        message(f"\tLoss: {train_loss:.4f}(train)\t|\tAcc: {train_acc * 100:.1f}%(train)")
        message(
            f"\tPrecision (NoCall|Dup|Del): "
            f"{nocall_prec * 100:.1f}% | {dup_prec * 100:.1f}% | {del_prec * 100:.1f}%"
        )
        message(
            f"\tRecall (NoCall|Dup|Del): "
            f"{nocall_recall * 100:.1f}% | {dup_recall * 100:.1f}% | {del_recall * 100:.1f}%"
        )

    message(f"Training complete in {total_timer.stop():.1f} s. Timing: {os.path.join(args.output, 'timing_train.json')}")
