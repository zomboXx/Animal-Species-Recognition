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


def load_predictor(bundle_path) -> Predictor:
    """TODO Phát: load real CNN bundle and return a Predictor. No silent fallback."""
    raise NotImplementedError('Phát: triển khai nạp bundle thật theo issue #2')
