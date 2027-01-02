"""Tiền xử lý ảnh dùng chung cho CNN và LBP."""
from dataclasses import dataclass
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreparedView:
    rgb: Image.Image  # RGB uint8, 224 x 224; same crop for CNN and LBP
    stages: dict[str, Image.Image]
    policy: str


def prepare_view(image: Image.Image, policy: str = 'P1') -> PreparedView:
    """Chỉnh hướng EXIF, ghép nền trắng và resize bằng nội suy song tuyến tính.

    P0 kéo giãn về 224×224. P1 đưa cạnh ngắn về 232 rồi crop giữa 224×224.
    Giữ nguyên ảnh đầu vào và để bước chuẩn hóa CNN cho bộ trích đặc trưng.
    """
    if policy not in {'P0', 'P1'}:
        raise ValueError('policy must be P0 or P1')

    img = ImageOps.exif_transpose(image)
    if img.has_transparency_data:
        rgba = img.convert('RGBA')
        background = Image.new('RGBA', rgba.size, 'white')
        img = Image.alpha_composite(background, rgba)

    original_rgb = img.convert('RGB')
    if policy == 'P0':
        view_rgb = original_rgb.resize((224, 224), Image.Resampling.BILINEAR)
    else:
        width, height = original_rgb.size
        scale = 232 / min(width, height)
        size = (round(width * scale), round(height * scale))
        resized = original_rgb.resize(size, Image.Resampling.BILINEAR)

        # Nếu dư một pixel lẻ, bỏ thêm ở bên phải hoặc phía dưới.
        left = (resized.width - 224) // 2
        top = (resized.height - 224) // 2
        view_rgb = resized.crop((left, top, left + 224, top + 224))

    return PreparedView(
        rgb=view_rgb,
        stages={'original_rgb': original_rgb, 'view_rgb': view_rgb},
        policy=policy,
    )
