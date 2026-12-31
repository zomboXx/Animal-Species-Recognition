"""Đại / #1: handcrafted texture branch, separate from legacy HOG features."""
from dataclasses import dataclass
import numpy as np
from .preprocessing import PreparedView


@dataclass(frozen=True)
class TextureFeatures:
    vector: np.ndarray
    maps: dict[str, np.ndarray]


def lbp_features(view: PreparedView, radii: tuple[int, ...] = (1,)) -> TextureFeatures:
    """TODO: uniform P=8, grid 4x4, 10 bins/cell -> 160 or 320 dimensions.

    Use uint8 grayscale of view.rgb; record borders/interpolation/normalization.
    Keep sample path IDs when caching; never align CNN/LBP by row order alone.
    """
    if radii not in {(1,), (1, 2)}:
        raise ValueError('Supported ablations: radii (1,) or (1, 2)')
    raise NotImplementedError('Đại: triển khai LBP theo issue #1')
