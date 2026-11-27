import math
import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange
from functools import partial

try:
    from local_attention import LocalAttention
except ImportError:  # optional: only needed when local attention heads are requested (never in WPCP)
    LocalAttention = None


def _require_local_attention():
    if LocalAttention is None:
        raise ImportError("local attention requested (local_heads > 0) but the local-attention package is not installed")
    return LocalAttention
from reversible import ReversibleSequence, SequentialSequence

# ------------------------------
# helpers
# ------------------------------

def exists(val):
    return val is not None

def empty(tensor):
    return tensor.numel() == 0

def default(val, d):
    return val if exists(val) else d

def cast_tuple(val):
    return (val,) if not isinstance(val, tuple) else val


# ------------------------------
# blocks
# ------------------------------

class ReZero(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.g = nn.Parameter(torch.tensor(1e-3))
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) * self.g


class PreScaleNorm(nn.Module):
    def __init__(self, dim, fn, eps=1e-5):
        super().__init__()
        self.fn = fn
        self.g = nn.Parameter(torch.ones(1))
        self.eps = eps

    def forward(self, x, **kwargs):
        n = torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        x = x / n * self.g
        return self.fn(x, **kwargs)


class PreLayerNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class Chunk(nn.Module):
    def __init__(self, chunks, fn, along_dim=-1):
        super().__init__()
        self.dim = along_dim
        self.chunks = chunks
        self.fn = fn

    def forward(self, x, **kwargs):
        if self.chunks == 1:
            return self.fn(x, **kwargs)
        chunks = x.chunk(self.chunks, dim=self.dim)
        return torch.cat([self.fn(c, **kwargs) for c in chunks], dim=self.dim)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0, activation=None, glu=False):
        super().__init__()
        activation = default(activation, nn.GELU)

        self.glu = glu
        self.w1 = nn.Linear(dim, dim * mult * (2 if glu else 1))
        self.act = activation()
        self.dropout = nn.Dropout(dropout)
        self.w2 = nn.Linear(dim * mult, dim)

    def forward(self, x, **kwargs):
        if not self.glu:
            x = self.w1(x)
            x = self.act(x)
        else:
            x, v = self.w1(x).chunk(2, dim=-1)
            x = self.act(x) * v

        x = self.dropout(x)
        x = self.w2(x)
        return x


# ------------------------------
# Standard softmax self-attention with optional local heads
# ------------------------------

class SelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        causal=False,
        heads=8,
        local_heads=0,
        local_window_size=256,
        dropout=0.0,
    ):
        super().__init__()
        assert dim % heads == 0, 'dimension must be divisible by number of heads'
        dim_head = dim // heads

        self.heads = heads
        self.global_heads = heads - local_heads
        assert self.global_heads >= 0, 'local_heads must be <= heads'

        self.causal = causal
        self.scale = dim_head ** -0.5
        self.local_attn = (
            _require_local_attention()(
                window_size=local_window_size,
                causal=causal,
                autopad=True,
                dropout=dropout,
                look_forward=int(not causal),
                rel_pos_emb_config=(dim_head, local_heads),
            )
            if local_heads > 0
            else None
        )

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context=None, mask=None, context_mask=None):
        b, n, _ = x.shape
        h = self.heads
        gh = self.global_heads

        cross_attend = exists(context)
        context = default(context, x)
        context_mask = default(context_mask, mask)

        q, k, v = self.to_q(x), self.to_k(context), self.to_v(context)

        q = rearrange(q, 'b n (h d) -> b h n d', h=h)
        k = rearrange(k, 'b n (h d) -> b h n d', h=h)
        v = rearrange(v, 'b n (h d) -> b h n d', h=h)

        (q, lq), (k, lk), (v, lv) = (
            (q[:, :gh], q[:, gh:]),
            (k[:, :gh], k[:, gh:]),
            (v[:, :gh], v[:, gh:]),
        )

        attn_outs = []

        # global softmax attention for first gh heads
        if not empty(q):
            # attention scores
            scores = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

            # key padding mask (on j dimension)
            if exists(context_mask):
                key_mask = context_mask[:, None, None, :]
                scores = scores.masked_fill(~key_mask, float('-inf'))

            # causal mask only when not cross-attending
            if self.causal and not cross_attend:
                i, j = scores.shape[-2], scores.shape[-1]
                causal_mask = torch.ones(i, j, dtype=torch.bool, device=scores.device).triu(1)
                scores = scores.masked_fill(causal_mask, float('-inf'))

            attn = scores.softmax(dim=-1)
            out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
            attn_outs.append(out)

        # local attention for remaining heads
        if not empty(lq):
            assert self.local_attn is not None, 'local_attn_heads > 0 requires LocalAttention'
            out_local = self.local_attn(lq, lk, lv, input_mask=mask)
            attn_outs.append(out_local)

        out = torch.cat(attn_outs, dim=1) if len(attn_outs) > 1 else attn_outs[0]
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return self.dropout(out)


# ------------------------------
# Stacked Transformer
# ------------------------------

class Transformer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        heads,
        local_attn_heads=0,
        local_window_size=256,
        causal=False,
        ff_mult=4,
        reversible=False,
        ff_chunks=1,
        use_scalenorm=False,
        use_rezero=False,
        ff_glu=False,
        ff_dropout=0.0,
        attn_dropout=0.0,
        cross_attend=False,
    ):
        super().__init__()
        layers = nn.ModuleList([])

        local_attn_heads = cast_tuple(local_attn_heads)
        local_attn_heads = local_attn_heads * depth if len(local_attn_heads) == 1 else local_attn_heads
        assert len(local_attn_heads) == depth, 'tuple specifying number of local attention heads per depth must be equal to the total depth'
        assert all(0 <= n <= heads for n in local_attn_heads), 'local attention head value must be less than the total number of heads'

        if use_scalenorm:
            wrapper_fn = partial(PreScaleNorm, dim)
        elif use_rezero:
            wrapper_fn = ReZero
        else:
            wrapper_fn = partial(PreLayerNorm, dim)

        for _, local_heads in zip(range(depth), local_attn_heads):
            layers.append(
                nn.ModuleList(
                    [
                        wrapper_fn(
                            SelfAttention(
                                dim,
                                causal=causal,
                                heads=heads,
                                local_heads=local_heads,
                                local_window_size=local_window_size,
                                dropout=attn_dropout,
                            )
                        ),
                        wrapper_fn(
                            Chunk(
                                ff_chunks,
                                FeedForward(dim, mult=ff_mult, dropout=ff_dropout, glu=ff_glu),
                                along_dim=1,
                            )
                        ),
                    ]
                )
            )

            if not cross_attend:
                continue

            # add cross-attention block (non-causal)
            layers.append(
                nn.ModuleList(
                    [
                        wrapper_fn(
                            SelfAttention(
                                dim,
                                causal=False,
                                heads=heads,
                                local_heads=0,
                                local_window_size=local_window_size,
                                dropout=attn_dropout,
                            )
                        ),
                        wrapper_fn(
                            Chunk(
                                ff_chunks,
                                FeedForward(dim, mult=ff_mult, dropout=ff_dropout, glu=ff_glu),
                                along_dim=1,
                            )
                        ),
                    ]
                )
            )

        execute_type = ReversibleSequence if reversible else SequentialSequence

        route_attn = ((True, False),) * depth * (2 if cross_attend else 1)
        route_context = ((False, False), (True, False)) * depth
        attn_route_map = {'mask': route_attn}
        context_route_map = {'context': route_context, 'context_mask': route_context} if cross_attend else {}
        self.net = execute_type(layers, args_route={**attn_route_map, **context_route_map})

    def forward(self, x, **kwargs):
        return self.net(x, **kwargs)


class TransformerLM(nn.Module):
    def __init__(
        self,
        *,
        num_tokens,
        max_seq_len,
        dim,
        depth,
        heads,
        local_attn_heads=0,
        local_window_size=256,
        causal=False,
        ff_mult=4,
        reversible=False,
        ff_chunks=1,
        ff_glu=False,
        emb_dropout=0.0,
        ff_dropout=0.0,
        attn_dropout=0.0,
        use_scalenorm=False,
        use_rezero=False,
        cross_attend=False,
    ):
        super().__init__()

        local_attn_heads = cast_tuple(local_attn_heads)

        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(num_tokens, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        self.dropout = nn.Dropout(emb_dropout)

        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

        self.transformer = Transformer(
            dim=dim,
            depth=depth,
            heads=heads,
            local_attn_heads=local_attn_heads,
            local_window_size=local_window_size,
            causal=causal,
            ff_mult=ff_mult,
            reversible=reversible,
            ff_chunks=ff_chunks,
            use_scalenorm=use_scalenorm,
            use_rezero=use_rezero,
            ff_glu=ff_glu,
            ff_dropout=ff_dropout,
            attn_dropout=attn_dropout,
            cross_attend=cross_attend,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, return_encodings=False, **kwargs):
        b, n = x.shape
        device = x.device

        x = self.token_emb(x)
        x += self.pos_emb(torch.arange(n, device=device))
        x = self.dropout(x)

        x = self.transformer(x, **kwargs)
        x = self.norm(x)

        if return_encodings:
            return x

        return x @ self.token_emb.weight.t()


