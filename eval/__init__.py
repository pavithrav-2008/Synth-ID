"""Person B module: differentiable compression layer, evaluation harness, survival plots.

    from eval import codec_layer, evaluate, bind_protect

Heavy model code (diffusers / transformers) lives in ``eval.models`` and is imported lazily.
"""
from .augment import AugmentConfig, random_augment
from .codec import CodecConfig, CodecLayer, codec_layer, diff_jpeg, identity_codec, quality_to_qtables
from .config import load_config
from .data import ImageFolder, SyntheticImages
from .harness import bind_protect, evaluate
from .stubs import fake_protect
from .transforms import Transform, default_suite

__all__ = [
    "AugmentConfig", "random_augment", "CodecConfig", "CodecLayer", "codec_layer", "diff_jpeg",
    "identity_codec", "quality_to_qtables", "load_config", "ImageFolder", "SyntheticImages",
    "bind_protect", "evaluate", "fake_protect", "Transform", "default_suite",
]
