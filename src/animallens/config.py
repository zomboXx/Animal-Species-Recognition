"""Serializable initial experiment settings."""
from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Config:
    seed: int = 42
    image_size: int = 128
    resize_mode: str = 'direct'
    feature_mode: str = 'hog'
    preprocessing: str = 'none'
    gamma: float = 1.0
    hog_orientations: int = 9
    hog_cell_size: int = 16
    hog_block_size: int = 2
    lbp_points: int = 8
    lbp_radius: int = 1
    lbp_grid_size: int = 4
    svm_c: float = 1.0

    def __post_init__(self):
        if self.feature_mode not in {'hog', 'hog_lbp'}:
            raise ValueError('feature_mode must be hog or hog_lbp')
        if self.preprocessing not in {'none', 'gamma', 'equalize'}:
            raise ValueError('Unknown preprocessing')
        if self.resize_mode != 'direct':
            raise ValueError('Only the documented direct-resize baseline is implemented')
        for value in [self.image_size, self.hog_orientations, self.hog_cell_size, self.hog_block_size, self.lbp_points, self.lbp_radius, self.lbp_grid_size]:
            if value < 1:
                raise ValueError('Image and feature dimensions must be positive')
        if self.image_size % self.hog_cell_size or self.image_size % self.lbp_grid_size:
            raise ValueError('Image size must be divisible by HOG cell and LBP grid size')
        if self.image_size // self.hog_cell_size < self.hog_block_size:
            raise ValueError('HOG block is larger than the image')
        if self.gamma <= 0 or self.svm_c <= 0:
            raise ValueError('gamma and svm_c must be positive')

    def to_dict(self):
        return asdict(self)


def load_config(path: str | Path):
    with Path(path).open('rb') as f:
        return Config(**tomllib.load(f))
