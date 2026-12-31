"""HOG and spatial uniform-LBP histograms, shared by all execution paths."""
import numpy as np
from skimage.feature import hog, local_binary_pattern

from .config import Config
from .images import preprocess, read_rgb


def extract_features(source, config: Config, visualize: bool = False):
    rgb = read_rgb(source)
    image, stages = preprocess(rgb, config)
    normalized = image.astype(np.float32) / 255.0
    result = hog(normalized, orientations=config.hog_orientations,
                 pixels_per_cell=(config.hog_cell_size, config.hog_cell_size),
                 cells_per_block=(config.hog_block_size, config.hog_block_size),
                 block_norm='L2-Hys', visualize=visualize, feature_vector=True)
    if visualize:
        hog_vector, stages['hog'] = result
        stages['original'] = rgb
        stages['normalized'] = normalized
    else:
        hog_vector = result
    parts = [np.asarray(hog_vector, dtype=np.float32)]
    if config.feature_mode == 'hog_lbp':
        lbp = local_binary_pattern(image, config.lbp_points, config.lbp_radius, method='uniform')
        width = config.image_size // config.lbp_grid_size
        bins = config.lbp_points + 2
        histograms = []
        for y in range(config.lbp_grid_size):
            for x in range(config.lbp_grid_size):
                patch = lbp[y*width:(y+1)*width, x*width:(x+1)*width]
                hist = np.bincount(patch.astype(np.int64).ravel(), minlength=bins).astype(np.float32)
                hist /= max(float(hist.sum()), 1.0)
                histograms.append(hist)
        parts.append(np.concatenate(histograms))
        if visualize:
            stages['lbp'] = lbp
    vector = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(vector).all():
        raise ValueError('Non-finite image features')
    return vector, stages if visualize else {}
