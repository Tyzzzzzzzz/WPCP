from torch import nn


class LocalAttention(nn.Module):
    """
    Minimal fallback stub for performer_pytorch.

    ECOLE configures Performer with local_heads=0, so this module should never
    be constructed or called during normal inference or finetuning here.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, *args, **kwargs):
        raise RuntimeError("LocalAttention stub was invoked, but ECOLE expects local_heads=0.")
