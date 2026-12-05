"""Person A: protection engine.

    from protect import protect
    x_prot = protect(x, eps=8/255, codec=codec_layer)   # x: (B,3,H,W) in [0,1]
"""
from .attack import ProtectConfig, protect
from .codec import identity_codec, load_codec

__all__ = ["protect", "ProtectConfig", "identity_codec", "load_codec"]
