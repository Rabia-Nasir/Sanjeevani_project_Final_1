"""Audio utility wrappers backed by sanjeevani.features.audio_features."""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from sanjeevani.features.audio_features import detect_audio_extension, load_audio_resilient

__all__ = ["detect_audio_extension", "load_audio_resilient"]
