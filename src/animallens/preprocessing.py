"""Đại / #1: implement this shared view before CNN baseline training."""
from dataclasses import dataclass
from PIL import Image


@dataclass(frozen=True)
class PreparedView:
    rgb: Image.Image  # RGB uint8, 224 x 224; same crop for CNN and LBP
    stages: dict[str, Image.Image]
    policy: str


def prepare_view(image: Image.Image, policy: str = 'P1') -> PreparedView:
    """TODO Đại: EXIF/alpha -> RGB -> P0 stretch or P1 short-232/center-224.

    Return stages: original_rgb, view_rgb. Do not apply CNN normalization here.
    Do not mutate the caller's image. Document resampling and white alpha matte.
    """
    if policy not in {'P0', 'P1'}:
        raise ValueError('policy must be P0 or P1')
    raise NotImplementedError('Đại: triển khai prepare_view theo issue #1')
