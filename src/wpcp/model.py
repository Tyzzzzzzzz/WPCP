"""The WPCP model, shared by train.py, predict.py and the environment check (one definition).

Contains PositionalEmbedding, CNVcaller (with the tokenizer and input-normalisation switches),
ResidualBlock, WES2WGSCNN and CNVcallerWithFrozenWESEncoder. Moved unchanged from train.py except for
the two CNVcaller switches, whose defaults reproduce the submitted model exactly.
"""
import torch
import torch.nn as nn

from performer_pytorch import Performer

TOKENIZERS = ("cnn", "linear")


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
    WPCP model: tokenizer (CNN by default), optional stats token, chromosome token, coordinate positional
    encoding, 3-layer Performer, classifier on the first token.

    Switches (defaults reproduce the submitted model and load its checkpoints with strict=True):
    - tokenizer="cnn" (Conv1d 1->64->128->embed_dim, attribute rds_embedding_cnn) or "linear"
      (nn.Linear(1, embed_dim) per token, attribute rds_embedding_linear);
    - input_norm=None or (mean, std): normalise valid input positions inside the model (ECOLE input);
      the mask is built from the raw -1 padding first, and padded positions stay zero.
    """

    def __init__(self, sequence_length, patch_size, depth, embed_dim, num_class, include_extreme, channels=1,
                 tokenizer="cnn", input_norm=None):
        super().__init__()
        self.sequence_length = sequence_length
        self.include_extreme = include_extreme
        if tokenizer not in TOKENIZERS:
            raise ValueError(f"tokenizer must be one of {TOKENIZERS}, got {tokenizer!r}")
        self.tokenizer = tokenizer
        # (mean, std) applied to valid input positions inside the model (ECOLE input); None = no normalisation
        self.input_norm = None if input_norm is None else (float(input_norm[0]), float(input_norm[1]))

        self.pos_emb = PositionalEmbedding(embed_dim)

        # Created at the same point as before, so the default model draws its initial weights identically.
        if tokenizer == "cnn":
            self.rds_embedding_cnn = nn.Sequential(
                nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(in_channels=128, out_channels=embed_dim, kernel_size=1),
            )
        else:
            # one token value -> embed_dim; a different attribute name, so checkpoints reveal their tokenizer
            self.rds_embedding_linear = nn.Linear(1, embed_dim)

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
        # The mask comes from the -1 padding of the raw input, before any normalisation
        # (normalised values can be negative).
        rds_mask = exon_signal[:, 0, :] != -1.0
        signal = exon_signal
        if self.input_norm is not None:
            norm_mean, norm_std = self.input_norm
            signal = (exon_signal - norm_mean) / norm_std
        cleaned_exon_signal = torch.where(
            rds_mask.unsqueeze(1),
            signal,
            torch.zeros_like(signal),
        )

        if self.tokenizer == "cnn":
            x_rds_embedded = self.rds_embedding_cnn(cleaned_exon_signal)
            x_rds = x_rds_embedded.transpose(1, 2)
        else:
            x_rds = self.rds_embedding_linear(cleaned_exon_signal.transpose(1, 2))  # (B, L, 1) -> (B, L, embed_dim)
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
