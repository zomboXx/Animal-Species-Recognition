"""Tạo hình và cấu hình G1-A từ một mẫu train đã khóa trong manifest v2."""
import csv
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from PIL import Image, UnidentifiedImageError

from animallens.preprocessing import prepare_view
from animallens.texture import lbp_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/figures/g1_a'
SAMPLE = 'data/raw/raw-img/cane/OIP---_cJbI6Ei26w5bW1urHewHaCf.jpeg'


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def check_inputs():
    alpha = Image.new('RGBA', (80, 60), (255, 0, 0, 128))
    alpha.getexif()[274] = 6
    view = prepare_view(alpha)
    assert view.stages['original_rgb'].size == (60, 80)
    assert alpha.size == (80, 60) and alpha.getexif()[274] == 6
    assert view.rgb.getpixel((0, 0)) == (255, 127, 127)
    assert prepare_view(Image.new('RGBA', (4, 4))).rgb.getpixel((0, 0)) == (255, 255, 255)
    try:
        Image.open(BytesIO(b'invalid image'))
    except UnidentifiedImageError:
        return
    raise AssertionError('Pillow accepted invalid image bytes')


def main():
    check_inputs()
    manifest = 'data/metadata/manifest.csv'
    mapping = 'data/metadata/class_mapping.json'
    labels = {r['source_folder']: r['label'] for r in json.loads(
        (ROOT / mapping).read_text(encoding='utf-8-sig'))}
    with (ROOT / manifest).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r['split'] for r in rows)
    assert counts == {'train': 18307, 'validation': 3941, 'test': 3930}
    assert len({r['path'] for r in rows}) == len(rows)
    assert len(labels) == 10 and all(labels[r['source_folder']] == r['label'] for r in rows)
    row = next(r for r in rows if r['path'] == SAMPLE)
    assert row['split'] == 'train' and digest(SAMPLE) == row['sha256']
    with Image.open(ROOT / SAMPLE) as im:
        p0, p1 = [prepare_view(im, p) for p in ('P0', 'P1')]
    for view in (p0, p1):
        assert view.rgb.mode == 'RGB' and view.rgb.size == (224, 224)
        one = lbp_features(view)
        both = lbp_features(view, (1, 2))
        assert one.vector.shape == (160,) and both.vector.shape == (320,)
        assert np.array_equal(one.vector, both.vector[:160])
        for result in (one, both):
            assert result.vector.dtype == np.float32 and np.isfinite(result.vector).all()
            assert np.allclose(result.vector.reshape(-1, 10).sum(1), 1)
        for m in both.maps.values():
            assert m.shape == (224, 224) and m.dtype == np.uint8 and m.max() <= 9

    OUT.mkdir(parents=True, exist_ok=True)
    original = p1.stages['original_rgb']
    fig = Figure(figsize=(12, 4.6))
    fig.subplots_adjust(left=.02, right=.98, top=.83, bottom=.13, wspace=.06)
    for ax, img, title in zip(fig.subplots(1, 3), [original, p0.rgb, p1.rgb],
                             ['Ảnh gốc RGB', 'P0 · Kéo giãn', 'P1 · Cắt giữa']):
        ax.imshow(img)
        ax.set_title(f'{title}  ·  {img.width} × {img.height}', pad=10)
        ax.axis('off')
    fig.text(.5, .045, f'Animals-10   /   train   /   {SAMPLE}', ha='center', fontsize=9)
    fig.savefig(OUT / 'preprocessing.png', dpi=160)

    features = lbp_features(p1, (1, 2))
    means = features.vector.reshape(2, 16, 10).mean(axis=1)
    fig = Figure(figsize=(12, 7.4))
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=.04, right=.98, bottom=.12, top=.91, hspace=.32, wspace=.24)
    for ax, img, title in zip(axes[:, 0], [p1.rgb, p1.rgb.convert('L')], ['P1 · RGB', 'P1 · Ảnh xám']):
        ax.imshow(img, cmap='gray')
        ax.set_title(title)
        ax.axis('off')
    for i, key in enumerate(('R1', 'R2')):
        ax, chart = axes[i, 1:]
        ax.imshow(features.maps[key], cmap='gray', vmin=0, vmax=9, interpolation='nearest')
        ax.set_title(f'Uniform LBP · {key}')
        ax.axis('off')
        chart.bar(range(10), means[i] * 100, color=['#087f83', '#ba5427'][i])
        chart.set(xticks=range(10), ylim=(0, means.max() * 115), xlabel='Mã LBP',
                  ylabel='Tần suất (%)', title=f'Trung bình 16 ô · {key}')
        chart.spines[['right', 'top']].set_visible(False)
    fig.text(.5, .025, f'Animals-10   /   train   /   {SAMPLE}', ha='center', fontsize=9)
    fig.savefig(OUT / 'lbp.png', dpi=160)

    config = {
        'task': 'G1-A', 'sample': row, 'manifest_version': 2, 'split_counts': counts,
        'sha256': {p: digest(p) for p in [manifest, mapping, 'src/animallens/preprocessing.py',
                                         'src/animallens/texture.py', 'scripts/visualize_g1_a.py']},
        'python': platform.python_version(),
        'packages': {p: version(p) for p in ['Pillow', 'numpy', 'scikit-image', 'matplotlib']},
        'preprocessing': {'exif': True, 'alpha_background': 'white', 'resize': 'bilinear',
                          'P0': 'stretch 224x224', 'P1': 'short 232, round, center crop 224x224'},
        'lbp': {'figure_policy': 'P1', 'gray': 'Pillow L uint8', 'method': 'uniform',
                'P': 8, 'radii': [[1], [1, 2]], 'dimensions': [160, 320], 'grid': [4, 4],
                'bins': 10, 'border': 'reflect', 'interpolation': 'bilinear',
                'normalization': 'L1 per cell', 'order': 'radius,row,column,bin',
                'mean_bin_frequencies': means.tolist()},
    }
    (OUT / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n',
                                     encoding='utf-8')
    print('PASS', original.size, means, OUT)


if __name__ == '__main__':
    main()
