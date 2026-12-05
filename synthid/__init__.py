"""SynthID-style protective watermarking: one pipeline over Person A's protector and Person B's
codec/evaluation layer, for images, video and voice.

    from synthid import protect_file, verify_file
    report = protect_file("photo.jpg", owner="kamesh")
    verify_file("photo.protected.jpg")
"""
from .pipeline import Settings, protect_file, protect_image_array, verify_file
from .router import detect_modality
from .vault import Vault

__all__ = ["protect_file", "verify_file", "protect_image_array", "Settings", "detect_modality", "Vault"]
