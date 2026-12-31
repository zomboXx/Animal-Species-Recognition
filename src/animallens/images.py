"""The shared, deterministic input pipeline used in train and inference."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage import color, exposure, util

from .config import Config


def read_rgb(source):
    """Read a path or file-like object; apply EXIF orientation and white alpha matte."""
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba)
        return np.asarray(image.convert('RGB')).copy()


def preprocess(rgb: np.ndarray, config: Config):
    resized = np.asarray(Image.fromarray(rgb).resize((config.image_size, config.image_size), Image.Resampling.BILINEAR))
    gray = util.img_as_ubyte(color.rgb2gray(resized))
    if config.preprocessing == 'gamma':
        processed = util.img_as_ubyte(exposure.adjust_gamma(gray.astype(np.float32) / 255.0, config.gamma))
    elif config.preprocessing == 'equalize':
        processed = util.img_as_ubyte(exposure.equalize_hist(gray))
    else:
        processed = gray.copy()
    return processed, {'resized_rgb': resized, 'gray': gray, 'processed': processed}
