"""Phát / #2. Import torch inside implementations, not at package/UI startup."""


def build_extractor(weights_id: str = 'IMAGENET1K_V2', device: str = 'cpu'):
    """TODO: MobileNetV2 -> 1280-d vector; eval/no_grad and frozen backbone.

    Download weights only when explicitly running training/setup. Apply weights
    normalization to prepare_view output; do not crop or resize a second time.
    """
    raise NotImplementedError('Phát: triển khai CNN extractor theo issue #2')


def train_head(config: dict, manifest_path, output_dir):
    """TODO: 10-logit linear head, CE loss, logs/config/checkpoint, train/val only.

    Use path as stable image ID. Save mapping, preprocessing and normalization
    with the bundle; fit any learned transform on train only.
    """
    raise NotImplementedError('Phát: triển khai train_head theo issue #2')
