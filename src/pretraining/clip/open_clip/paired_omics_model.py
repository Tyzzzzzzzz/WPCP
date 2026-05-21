import math
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _default(value, default):
    return value if value is not None else default


def _exists(value):
    return value is not None


def softmax_kernel(data, *, projection_matrix, is_query, eps=1e-4):
    batch_size, num_heads, *_ = data.shape
    data_normalizer = data.shape[-1] ** -0.25
    ratio = projection_matrix.shape[0] ** -0.5

    projection = projection_matrix.unsqueeze(0).unsqueeze(0).expand(batch_size, num_heads, -1, -1)
    data_dash = torch.einsum('...nd,...jd->...nj', data_normalizer * data, projection)

    diag_data = (data ** 2).sum(dim=-1, keepdim=True) * (data_normalizer ** 2) / 2.0
    if is_query:
        data_dash = ratio * (torch.exp(data_dash - diag_data - data_dash.max(dim=-1, keepdim=True).values) + eps)
    else:
        data_dash = ratio * (torch.exp(data_dash - diag_data - data_dash.max()) + eps)
    return data_dash


def gaussian_orthogonal_random_matrix(nb_rows, nb_columns, scaling=0, device=None):
    nb_full_blocks = int(nb_rows / nb_columns)
    block_list = []

    for _ in range(nb_full_blocks):
        unstructured_block = torch.randn((nb_columns, nb_columns), device=device)
        q, _ = torch.linalg.qr(unstructured_block.cpu(), mode="reduced")
        block_list.append(q.t().to(device))

    remaining_rows = nb_rows - nb_full_blocks * nb_columns
    if remaining_rows > 0:
        unstructured_block = torch.randn((nb_columns, nb_columns), device=device)
        q, _ = torch.linalg.qr(unstructured_block.cpu(), mode="reduced")
        block_list.append(q.t().to(device)[:remaining_rows])

    final_matrix = torch.cat(block_list, dim=0)
    if scaling == 0:
        multiplier = torch.randn((nb_rows, nb_columns), device=device).norm(dim=1)
    elif scaling == 1:
        multiplier = math.sqrt(float(nb_columns)) * torch.ones((nb_rows,), device=device)
    else:
        raise ValueError(f"Invalid scaling value: {scaling}")

    return torch.diag(multiplier) @ final_matrix


def linear_attention(q, k, v):
    d_inv = 1.0 / torch.einsum('...nd,...d->...n', q, k.sum(dim=-2))
    context = torch.einsum('...nd,...ne->...de', k, v)
    return torch.einsum('...de,...nd,...n->...ne', context, q, d_inv)


class FastAttention(nn.Module):
    def __init__(self, dim_heads, nb_features=None, feature_redraw_interval=1000):
        super().__init__()
        self.dim_heads = dim_heads
        self.nb_features = _default(nb_features, int(dim_heads * math.log(dim_heads)))
        self.feature_redraw_interval = feature_redraw_interval
        self.register_buffer('calls_since_last_redraw', torch.tensor(0), persistent=True)
        projection_matrix = gaussian_orthogonal_random_matrix(
            nb_rows=self.nb_features,
            nb_columns=dim_heads,
        )
        self.register_buffer('projection_matrix', projection_matrix, persistent=True)

    def _redraw_projection_matrix(self, device):
        self.projection_matrix = gaussian_orthogonal_random_matrix(
            nb_rows=self.nb_features,
            nb_columns=self.dim_heads,
            device=device,
        )
        self.calls_since_last_redraw.zero_()

    def forward(self, q, k, v):
        device = q.device
        if _exists(self.feature_redraw_interval) and self.calls_since_last_redraw >= self.feature_redraw_interval:
            self._redraw_projection_matrix(device)
        else:
            self.calls_since_last_redraw.add_(1)

        q = softmax_kernel(q, projection_matrix=self.projection_matrix, is_query=True)
        k = softmax_kernel(k, projection_matrix=self.projection_matrix, is_query=False)
        return linear_attention(q, k, v)


class PreLayerNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        hidden_dim = dim * mult
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class PerformerSelfAttention(nn.Module):
    def __init__(self, dim, heads=8, nb_features=None, dropout=0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"Hidden dim {dim} must be divisible by number of heads {heads}.")

        self.heads = heads
        self.dim_head = dim // heads
        self.fast_attention = FastAttention(self.dim_head, nb_features=nb_features)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        q = self.to_q(x).view(batch_size, seq_len, self.heads, self.dim_head).permute(0, 2, 1, 3)
        k = self.to_k(x).view(batch_size, seq_len, self.heads, self.dim_head).permute(0, 2, 1, 3)
        v = self.to_v(x).view(batch_size, seq_len, self.heads, self.dim_head).permute(0, 2, 1, 3)

        if mask is not None:
            mask_4d = mask[:, None, :, None].to(dtype=q.dtype)
            q = q * mask_4d
            k = k * mask_4d
            v = v * mask_4d

        out = self.fast_attention(q, k, v)
        out = out.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, self.heads * self.dim_head)
        out = self.dropout(self.to_out(out))
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(dtype=out.dtype)
        return out


class PerformerEncoder(nn.Module):
    def __init__(self, dim, depth, heads, ff_mult=4, ff_dropout=0.0, attn_dropout=0.0, nb_features=None):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PreLayerNorm(dim, PerformerSelfAttention(dim, heads=heads, nb_features=nb_features, dropout=attn_dropout)),
                PreLayerNorm(dim, FeedForward(dim, mult=ff_mult, dropout=ff_dropout)),
            ])
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = x + attn(x, mask=mask)
            x = x + ff(x)
            if mask is not None:
                x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        return self.norm(x)


class CNVRegionTower(nn.Module):
    def __init__(self, cfg: Dict[str, Any], embed_dim: int, max_seq_len_override: Optional[int] = None):
        super().__init__()
        cfg = dict(cfg)
        self.max_seq_len = int(_default(max_seq_len_override, cfg.get("max_seq_len", 2048)))
        self.width = int(cfg.get("width", 192))
        self.layers = int(cfg.get("layers", 3))
        self.heads = int(cfg.get("heads", 8))
        self.ff_mult = int(cfg.get("ff_mult", 4))
        self.use_stats_token = bool(cfg.get("use_stats_token", True))
        conv_channels = cfg.get("conv_channels", [64, 128])
        if len(conv_channels) != 2:
            raise ValueError("conv_channels must contain exactly two intermediate channel sizes.")

        self.signal_embed = nn.Sequential(
            nn.Conv1d(1, int(conv_channels[0]), kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(int(conv_channels[0]), int(conv_channels[1]), kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(int(conv_channels[1]), self.width, kernel_size=1),
        )
        self.stats_to_token = nn.Linear(4, self.width) if self.use_stats_token else None
        self.performer = PerformerEncoder(
            dim=self.width,
            depth=self.layers,
            heads=self.heads,
            ff_mult=self.ff_mult,
            ff_dropout=float(cfg.get("ff_dropout", 0.0)),
            attn_dropout=float(cfg.get("attn_dropout", 0.0)),
            nb_features=cfg.get("nb_features"),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(self.width),
            nn.Linear(self.width, self.width),
            nn.GELU(),
            nn.Linear(self.width, embed_dim),
        )

        # Keep a conventional image_size so generic OpenCLIP transform creation remains a no-op-compatible path.
        self.image_size = 224

    def build_attention_mask(self, region_batch: torch.Tensor) -> torch.Tensor:
        seq = region_batch[..., :self.max_seq_len]
        seq_mask = seq != -1
        if self.use_stats_token:
            stats_mask = torch.ones(seq_mask.shape[0], 1, dtype=torch.bool, device=region_batch.device)
            return torch.cat([stats_mask, seq_mask], dim=1)
        return seq_mask

    def _pool(self, encoded_tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.use_stats_token:
            return encoded_tokens[:, 0]

        valid = mask.unsqueeze(-1).to(dtype=encoded_tokens.dtype)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (encoded_tokens * valid).sum(dim=1) / denom

    def forward(self, region_batch: torch.Tensor) -> torch.Tensor:
        seq = region_batch[..., :self.max_seq_len]
        stats = region_batch[..., self.max_seq_len:self.max_seq_len + 4]

        seq_mask = seq != -1
        seq = torch.where(seq_mask, seq, torch.zeros_like(seq))

        signal_tokens = self.signal_embed(seq.unsqueeze(1)).transpose(1, 2)
        signal_tokens = signal_tokens * seq_mask.unsqueeze(-1).to(dtype=signal_tokens.dtype)

        if self.use_stats_token:
            stats_token = self.stats_to_token(stats).unsqueeze(1)
            tokens = torch.cat([stats_token, signal_tokens], dim=1)
        else:
            tokens = signal_tokens

        attn_mask = self.build_attention_mask(region_batch)
        encoded = self.performer(tokens, mask=attn_mask)
        pooled = self._pool(encoded, attn_mask)
        return self.proj(pooled)

    def lock(self, unlocked_groups=0, freeze_bn_stats=False):
        del unlocked_groups, freeze_bn_stats
        for param in self.parameters():
            param.requires_grad = False

    def set_grad_checkpointing(self, enable=True):
        del enable

    def no_weight_decay(self):
        return set()


class PairedOmicsCLIP(nn.Module):
    output_dict: torch.jit.Final[bool]

    def __init__(
            self,
            embed_dim: int,
            vision_cfg: Dict[str, Any],
            text_cfg: Dict[str, Any],
            quick_gelu: bool = False,
            init_logit_scale: float = np.log(1 / 0.07),
            init_logit_bias: Optional[float] = None,
            nonscalar_logit_scale: bool = False,
            cast_dtype: Optional[torch.dtype] = None,
            output_dict: bool = False,
            paired_omics_max_len: Optional[int] = None,
    ):
        super().__init__()
        del quick_gelu, cast_dtype

        self.output_dict = output_dict
        self.paired_omics = True
        self.visual = CNVRegionTower(vision_cfg, embed_dim, max_seq_len_override=paired_omics_max_len)
        self.text = CNVRegionTower(text_cfg, embed_dim, max_seq_len_override=paired_omics_max_len)

        lshape = [1] if nonscalar_logit_scale else []
        self.logit_scale = nn.Parameter(torch.ones(lshape) * init_logit_scale)
        if init_logit_bias is not None:
            self.logit_bias = nn.Parameter(torch.ones(lshape) * init_logit_bias)
        else:
            self.logit_bias = None

    def lock_image_tower(self, unlocked_groups=0, freeze_bn_stats=False):
        self.visual.lock(unlocked_groups=unlocked_groups, freeze_bn_stats=freeze_bn_stats)

    def lock_text_tower(self, unlocked_layers: int = 0, freeze_layer_norm: bool = True):
        del unlocked_layers, freeze_layer_norm
        self.text.lock()

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.visual.set_grad_checkpointing(enable)
        self.text.set_grad_checkpointing(enable)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def encode_wes(self, wes, normalize: bool = False):
        features = self.visual(wes)
        return F.normalize(features, dim=-1) if normalize else features

    def encode_wgs(self, wgs, normalize: bool = False):
        features = self.text(wgs)
        return F.normalize(features, dim=-1) if normalize else features

    def encode_image(self, image, normalize: bool = False):
        return self.encode_wes(image, normalize=normalize)

    def encode_text(self, text, normalize: bool = False):
        return self.encode_wgs(text, normalize=normalize)

    def get_logits(self, image, text):
        image_features = self.encode_image(image, normalize=True)
        text_features = self.encode_text(text, normalize=True)
        image_logits = self.logit_scale.exp() * image_features @ text_features.T
        if self.logit_bias is not None:
            image_logits += self.logit_bias
        return image_logits, image_logits.T

    def forward(self, image: Optional[torch.Tensor] = None, text: Optional[torch.Tensor] = None):
        image_features = self.encode_image(image, normalize=True) if image is not None else None
        text_features = self.encode_text(text, normalize=True) if text is not None else None

        if self.output_dict:
            out_dict = {
                "image_features": image_features,
                "text_features": text_features,
                "logit_scale": self.logit_scale.exp(),
            }
            if self.logit_bias is not None:
                out_dict["logit_bias"] = self.logit_bias
            return out_dict

        if self.logit_bias is not None:
            return image_features, text_features, self.logit_scale.exp(), self.logit_bias
        return image_features, text_features, self.logit_scale.exp()
