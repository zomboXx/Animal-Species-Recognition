"""Backend seam for Tín's UI and Phát's trained model."""
from typing import Protocol
from PIL import Image
from .contracts import Prediction, Score


class Predictor(Protocol):
    def predict(self, image: Image.Image) -> Prediction: ...


class UnavailablePredictor:
    def predict(self, image: Image.Image) -> Prediction:
        return Prediction(status='unavailable', message='Chưa có mô hình CNN đã huấn luyện.')


class FixturePredictor:
    """Fixed UI test data, entirely independent of image content. Never evaluate."""
    def predict(self, image: Image.Image) -> Prediction:
        return Prediction(status='fixture', label='cat',
                          top_k=(Score('cat', 0.6), Score('dog', 0.4)),
                          score_type='softmax', model_role='fixture',
                          message='Dữ liệu kiểm thử cố định, không nhận dạng nội dung ảnh.')


class CNNPredictor:
    """Self-contained bundle: no weights download, same preprocessing as train."""
    def __init__(self, bundle_path, device='cpu'):
        import torch
        from pathlib import Path
        from .cnn import build_extractor, resolve_device, sha256, MEAN, STD, WEIGHTS_ID
        path = Path(bundle_path)
        if not path.is_file():
            raise FileNotFoundError(f'Bundle does not exist: {path}')
        self.device = resolve_device(device)
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        meta = bundle['metadata']
        if (meta['format_version'] != 1 or meta['architecture'] != 'mobilenet_v2'
                or meta['weights_id'] != WEIGHTS_ID or meta['feature_dim'] != 1280
                or meta['num_classes'] != 10 or meta['policy'] != 'P1'
                or meta['model_role'] != 'T1-pilot'
                or meta['normalization'] != {'mean': MEAN, 'std': STD}):
            raise ValueError('Unsupported bundle metadata or normalization')
        self.metadata = meta
        mapping = meta['class_mapping']
        self.labels = [m['label'] for m in mapping]
        if [m['class_id'] for m in mapping] != list(range(10)) or len(set(self.labels)) != 10:
            raise ValueError('Invalid bundle class mapping')
        if sha256(Path(__file__).with_name('preprocessing.py')) != meta['preprocessing_sha256']:
            raise ValueError('Preprocessing source differs from training; review before use')
        self.extractor = build_extractor(None, self.device)
        self.extractor.load_state_dict(bundle['extractor_state'], strict=True)
        self.head = torch.nn.Linear(1280, 10).to(self.device).eval()
        self.head.load_state_dict(bundle['head_state'], strict=True)
        self.head.requires_grad_(False)
        for values in list(self.extractor.state_dict().values()) + list(self.head.state_dict().values()):
            if not torch.isfinite(values).all():
                raise ValueError('Non-finite bundle weights')

    def predict(self, image: Image.Image) -> Prediction:
        import time
        import torch
        from .cnn import view_tensor
        from .preprocessing import prepare_view
        if not isinstance(image, Image.Image):
            raise ValueError('predict expects a decoded PIL image')
        started = time.perf_counter()
        view = prepare_view(image, policy=self.metadata['policy'])
        with torch.no_grad():
            scores = self.head(self.extractor(view_tensor(view).unsqueeze(0).to(self.device))).softmax(1)[0].cpu()
        values, indices = scores.sort(descending=True)
        top_k = tuple(Score(self.labels[int(i)], float(v)) for i, v in zip(indices, values))
        return Prediction(status='ok', label=top_k[0].label, top_k=top_k,
                          score_type='softmax', elapsed_ms=(time.perf_counter() - started) * 1000,
                          stages=view.stages, model_role=self.metadata['model_role'],
                          message='Baseline T1 pilot; softmax score không phải Accuracy của ảnh.')


def load_predictor(bundle_path, device='cpu') -> Predictor:
    """Load a local real bundle or raise; never silently fall back to fixture."""
    import pickle
    try:
        return CNNPredictor(bundle_path, device)
    except (KeyError, TypeError, IndexError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f'Invalid CNN bundle: {exc}') from exc
