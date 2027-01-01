"""Trích đặc trưng kết cấu LBP từ cùng vùng ảnh với CNN."""
from dataclasses import dataclass

import numpy as np
from skimage.feature import local_binary_pattern

from .preprocessing import PreparedView


@dataclass(frozen=True)
class TextureFeatures:
    vector: np.ndarray
    maps: dict[str, np.ndarray]


def lbp_features(view: PreparedView, radii: tuple[int, ...] = (1,)) -> TextureFeatures:
    """Uniform LBP với 8 điểm lấy mẫu trên ảnh xám uint8 của Pillow.

    Phản chiếu biên ảnh, nội suy song tuyến tính tại điểm lấy mẫu không nguyên.
    Mỗi bản đồ R1/R2 chia thành 4×4 ô. Ghép histogram 10 bin chuẩn hóa L1
    theo thứ tự bán kính, hàng, cột để tạo vector float32 dài 160 hoặc 320.
    """
    if radii not in {(1,), (1, 2)}:
        raise ValueError('Supported ablations: radii (1,) or (1, 2)')
    if view.rgb.size != (224, 224) or view.rgb.mode != 'RGB':
        raise ValueError('Expected a 224x224 RGB image from prepare_view')

    gray = np.asarray(view.rgb.convert('L'), dtype=np.uint8)
    maps = {}
    histograms = []
    cell_size = 224 // 4

    for radius in radii:
        # Tính trên toàn ảnh trước khi chia ô để giữ lân cận giữa các ô.
        padded = np.pad(gray, radius, mode='reflect')
        codes = local_binary_pattern(padded, P=8, R=radius, method='uniform')
        lbp = codes[radius:-radius, radius:-radius].astype(np.uint8)
        maps[f'R{radius}'] = lbp

        for y in range(0, 224, cell_size):
            for x in range(0, 224, cell_size):
                cell = lbp[y:y + cell_size, x:x + cell_size]
                # Bin 0–8 đếm số bit 1 của mẫu uniform, bin 9 gom các mẫu còn lại.
                hist = np.bincount(cell.ravel(), minlength=10).astype(np.float32)
                hist /= cell.size
                histograms.append(hist)

    return TextureFeatures(vector=np.concatenate(histograms), maps=maps)
