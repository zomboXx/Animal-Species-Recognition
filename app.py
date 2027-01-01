"""Streamlit UI for AnimalLens (G1-C / issue #3).

Supports:
- Safe startup in `unavailable` mode without PyTorch/trained weights.
- Explicit labeled `fixture` mode via `FixturePredictor` for UI/adapter testing.
- Optional real backend integration via `animallens.inference.load_predictor`.
- Vietnamese/English class label mapping, backend stage visualization, error
  handling for empty/invalid inputs and malformed backend responses, and the
  `RunResult` comparison + planned T0-T3 ablation protocol view.
"""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from animallens.contracts import Prediction, RunResult, Score
from animallens.experiments import read_experiment, read_results
from animallens.inference import FixturePredictor, Predictor, UnavailablePredictor, load_predictor

ROOT = Path(__file__).resolve().parent
CLASS_MAPPING_PATH = ROOT / 'data/metadata/class_mapping.json'
EXPERIMENTS_CONFIG_PATH = ROOT / 'configs/experiments.toml'
RUNS_DIR = ROOT / 'artifacts/runs'

STAGE_LABELS = {
    'original_rgb': 'Ảnh gốc (RGB)',
    'view_rgb': 'Ảnh sau tiền xử lý (224x224)',
    'lbp_r1': 'Bản đồ LBP (R=1)',
    'lbp_r2': 'Bản đồ LBP (R=2)',
}


def load_class_mapping(path: Path = CLASS_MAPPING_PATH) -> dict[str, dict[str, Any]]:
    """Load label -> metadata mapping from the shared class_mapping.json."""
    try:
        entries = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(entries, list):
            return {}
        return {
            str(entry['label']): entry
            for entry in entries
            if isinstance(entry, dict) and 'label' in entry
        }
    except (OSError, ValueError, TypeError):
        return {}


def format_class_label(label: str, mapping: dict[str, dict[str, Any]]) -> str:
    """Format canonical English label alongside Vietnamese display name."""
    entry = mapping.get(label)
    if entry and entry.get('label_vi'):
        return f"{entry['label_vi']} ({label})"
    return label


def resolve_backend(fixture_mode: bool, bundle_path_text: str) -> tuple[Predictor, str | None, str | None]:
    """Select UI predictor backend without crashing if real backend is absent."""
    if fixture_mode:
        return FixturePredictor(), None, None

    cleaned = bundle_path_text.strip()
    if not cleaned:
        return UnavailablePredictor(), None, None

    candidate = Path(cleaned)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if not candidate.exists():
        return UnavailablePredictor(), None, f'Không tìm thấy đường dẫn bundle: `{cleaned}`.'

    try:
        predictor = load_predictor(candidate)
    except NotImplementedError as exc:
        return UnavailablePredictor(), None, f'Backend mô hình thật chưa được triển khai: {exc}'
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        return UnavailablePredictor(), None, f'Không nạp được mô hình từ `{cleaned}`: {exc}'

    if not hasattr(predictor, 'predict') or not callable(predictor.predict):
        return UnavailablePredictor(), None, 'Backend trả về từ `load_predictor` không hợp lệ (thiếu `predict`).'

    return predictor, f'Đã kết nối backend mô hình thật: `{cleaned}`.', None


def load_uploaded_image(uploaded_file: Any) -> tuple[Image.Image, dict[str, Any]]:
    """Read and validate uploaded JPG/PNG bytes into a standalone RGB PIL image."""
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError('File ảnh rỗng (0 byte).')

    with Image.open(BytesIO(raw_bytes)) as image:
        image.load()
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError('Kích thước ảnh không hợp lệ.')
        meta = {
            'name': getattr(uploaded_file, 'name', 'uploaded_image'),
            'format': image.format or 'Không rõ',
            'mode': image.mode,
            'size': f'{width} x {height}',
            'bytes': len(raw_bytes),
        }
        rgb_preview = image.convert('RGB').copy()
    return rgb_preview, meta


def validate_prediction(result: Any) -> Prediction:
    """Validate backend Prediction output against shared contracts."""
    if not isinstance(result, Prediction):
        raise ValueError('Backend trả về kiểu dữ liệu không đúng hợp đồng `Prediction`.')
    if result.status != 'unavailable':
        if not all(isinstance(entry, Score) for entry in result.top_k):
            raise ValueError('Danh sách `top_k` chứa phần tử không đúng kiểu `Score`.')
    return result


def _prepare_stage_for_display(stage_value: Any) -> Image.Image | np.ndarray:
    """Normalize a stage image/array for safe Streamlit rendering."""
    if isinstance(stage_value, Image.Image):
        return stage_value
    if isinstance(stage_value, np.ndarray):
        arr = stage_value
        if arr.ndim not in {2, 3}:
            raise ValueError('Mảng ảnh trung gian phải có 2 hoặc 3 chiều.')
        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(np.max(arr)) if arr.size else 1.0
            min_val = float(np.min(arr)) if arr.size else 0.0
            if min_val < 0.0 or max_val > 1.0:
                span = max(max_val - min_val, 1e-12)
                arr = (arr - min_val) / span
        return arr
    raise ValueError(f'Không hỗ trợ hiển thị kiểu stage: {type(stage_value).__name__}')


def render_stages(stages: dict[str, Any]) -> None:
    """Render exact intermediate stage images provided by the backend."""
    with st.expander('Ảnh trung gian từ backend', expanded=bool(stages)):
        if not stages:
            st.caption(
                'Backend hiện tại chưa trả về ảnh trung gian (`stages`). '
                'Khi tích hợp pipeline của Đại và Phát, các ảnh `original_rgb` và `view_rgb` '
                'từ backend sẽ hiển thị trực tiếp tại đây.'
            )
            return

        items = list(stages.items())
        for start in range(0, len(items), 4):
            chunk = items[start : start + 4]
            cols = st.columns(len(chunk))
            for col, (key, value) in zip(cols, chunk):
                title = STAGE_LABELS.get(key, key)
                try:
                    display_obj = _prepare_stage_for_display(value)
                    col.image(display_obj, caption=title, clamp=True)
                except (ValueError, OSError, TypeError) as exc:
                    col.warning(f'Không hiển thị được `{key}`: {exc}')


def show_prediction(raw_result: Any, mapping: dict[str, dict[str, Any]]) -> None:
    """Validate and render a Prediction result cleanly without inventing metrics."""
    try:
        result = validate_prediction(raw_result)
    except ValueError as exc:
        st.error(f'Dữ liệu dự đoán từ backend không hợp lệ: {exc}')
        return

    if result.status == 'unavailable':
        st.info(result.message or 'Chưa có mô hình CNN đã huấn luyện.')
        if result.stages:
            render_stages(result.stages)
        return

    display_label = format_class_label(result.label or '', mapping)
    if result.status == 'fixture':
        st.warning(result.message or 'Dữ liệu kiểm thử cố định, không phải kết quả nhận dạng ảnh.')
    else:
        st.success(f'Dự đoán: {display_label}')

    meta_cols = st.columns(3)
    meta_cols[0].metric('Nhãn dự đoán', display_label)
    meta_cols[1].metric('Thời gian suy luận', f'{result.elapsed_ms:.1f} ms')
    meta_cols[2].metric('Vai trò backend', result.model_role)

    rows = [
        {
            'Nhãn hiển thị': format_class_label(score_entry.label, mapping),
            'Nhãn chuẩn': score_entry.label,
            'Điểm': score_entry.score,
        }
        for score_entry in result.top_k
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    if result.score_type == 'softmax':
        st.caption('Softmax score không phải độ chính xác của từng ảnh.')
    elif result.score_type == 'decision':
        st.caption('Decision score không phải xác suất hoặc độ chính xác của từng ảnh.')

    render_stages(result.stages)


def load_planned_configs(config_path: Path = EXPERIMENTS_CONFIG_PATH) -> list[dict[str, Any]]:
    """Load planned T0-T3 ablation settings from configs/experiments.toml."""
    configs = []
    for run_id in ('T0', 'T1', 'T2', 'T3'):
        configs.append(read_experiment(config_path, run_id))
    return configs


def format_planned_protocol_markdown(configs: list[dict[str, Any]]) -> str:
    """Build a Markdown table for planned T0-T3 runs without using st.dataframe."""
    lines = [
        '| Run | Policy tiền xử lý | Bán kính LBP | Số chiều đầu vào head | Mục đích so sánh |',
        '|---|---|---|---|---|',
    ]
    purposes = {
        'T0': 'Kéo giãn 224x224 (P0), không LBP — so tiền xử lý với T1',
        'T1': 'Cạnh ngắn 232 + crop 224 (P1), không LBP — baseline CNN',
        'T2': 'P1 + uniform LBP R=(1,) (160 chiều) — kiểm tra nhánh LBP',
        'T3': 'P1 + uniform LBP R=(1, 2) (320 chiều) — ablation đa tỉ lệ',
    }
    for cfg in configs:
        run_id = cfg['run_id']
        radii = cfg.get('lbp_radii', [])
        lbp_dims = len(radii) * int(cfg.get('lbp_grid', 4)) ** 2 * 10
        total_dims = 1280 + lbp_dims
        radii_label = str(radii) if radii else 'Không dùng'
        lines.append(
            f"| `{run_id}` | `{cfg['policy']}` | `{radii_label}` | `{total_dims}` | {purposes.get(run_id, '')} |"
        )
    return '\n'.join(lines)


def render_recognize_tab(backend: Predictor, fixture_mode: bool, mapping: dict[str, dict[str, Any]], backend_notice: str | None, backend_error: str | None) -> None:
    """Render the image recognition & adapter inspection tab."""
    if backend_notice:
        st.success(backend_notice)
    if backend_error:
        st.error(backend_error)

    uploaded = st.file_uploader('Chọn ảnh JPG hoặc PNG', type=['jpg', 'jpeg', 'png'])

    if st.button('Nhận dạng'):
        if uploaded is None:
            st.warning('Hãy chọn ảnh trước.')
        else:
            try:
                preview, meta = load_uploaded_image(uploaded)
                st.image(preview, caption=f"Ảnh tải lên: {meta['name']} ({meta['size']}, {meta['format']})", width=320)
                raw_result = backend.predict(preview)
                show_prediction(raw_result, mapping)
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                st.error(f'Không đọc được ảnh ({exc}). Hãy chọn một ảnh JPG/PNG hợp lệ.')
            except Exception as exc:  # noqa: BLE001 - guard UI against unexpected backend failures
                st.error(f'Backend gặp lỗi khi xử lý ảnh: {exc}')

    if fixture_mode and st.button('Kiểm tra kết nối'):
        try:
            raw_result = backend.predict(Image.new('RGB', (8, 8)))
            show_prediction(raw_result, mapping)
            st.caption('Kiểm tra adapter bằng ảnh tổng hợp; không phải thí nghiệm trên dataset.')
        except Exception as exc:  # noqa: BLE001
            st.error(f'Không kiểm tra được adapter fixture: {exc}')

    if not fixture_mode and not backend_notice:
        st.info('Chưa có model. Phát sẽ cung cấp bộ dự đoán; Đại cung cấp bước xử lý ảnh chung.')


def render_compare_tab(runs_dir: Path = RUNS_DIR, config_path: Path = EXPERIMENTS_CONFIG_PATH) -> None:
    """Render measured RunResult comparison and the planned ablation protocol."""
    try:
        results: list[RunResult] = read_results(runs_dir)
        if results:
            rows = [
                {
                    'Run': r.run_id,
                    'Split': r.split,
                    'Số ảnh': r.n_samples,
                    'Accuracy (0-1)': round(r.accuracy, 4),
                    'Macro Precision (0-1)': round(r.macro_precision, 4),
                    'Macro Recall (0-1)': round(r.macro_recall, 4),
                    'Macro F1 (0-1)': round(r.macro_f1, 4),
                    'Thời gian (ms)': round(r.elapsed_ms, 1),
                    'Minh chứng': r.evidence_kind,
                }
                for r in results
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption(
                'Tất cả chỉ số dùng tỷ lệ trong đoạn [0, 1] (ví dụ 0.8500 tương ứng 85.00%), '
                'không phải giá trị phần trăm. Chỉ đối chiếu trực tiếp các run trên cùng một split.'
            )
            splits = {r.split for r in results}
            if len(splits) > 1:
                st.warning('Đang hiển thị kết quả từ nhiều split khác nhau; hãy lọc theo cùng split khi chọn cấu hình.')
        else:
            st.info('Chưa có kết quả thí nghiệm CNN. Bảng chỉ xuất hiện khi có kết quả đo thật.')
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        st.error(f'Không đọc được kết quả từ `{runs_dir.name}`: {exc}')

    with st.expander('Giao thức Ablation dự kiến (T0–T3) — chưa có số liệu đo', expanded=True):
        st.caption(
            'Thiết kế chi tiết xem tại `docs/ABLATION_PLAN.md` và `configs/experiments.toml`. '
            'Chỉ chọn cấu hình bằng `validation` (3.941 ảnh); không dùng `test` để tinh chỉnh.'
        )
        try:
            planned = load_planned_configs(config_path)
            st.markdown(format_planned_protocol_markdown(planned))
        except (OSError, ValueError, TypeError) as exc:
            st.error(f'Không đọc được cấu hình thí nghiệm dự kiến: {exc}')


def main() -> None:
    st.set_page_config(page_title='AnimalLens', layout='wide')
    st.title('AnimalLens')
    st.caption('Bộ khung phát triển — chưa có mô hình CNN đã huấn luyện.')

    fixture_mode = st.sidebar.checkbox('Chế độ kiểm thử giao diện', value=False)
    if fixture_mode:
        st.warning('Dữ liệu kiểm thử cố định, không phải kết quả nhận dạng ảnh.')

    bundle_path_text = st.sidebar.text_input(
        'Đường dẫn bundle mô hình thật (tùy chọn)',
        value='',
        placeholder='Ví dụ: artifacts/models/t1_bundle',
        disabled=fixture_mode,
    )

    mapping = load_class_mapping()
    backend, backend_notice, backend_error = resolve_backend(fixture_mode, bundle_path_text)

    recognize, compare = st.tabs(['Nhận dạng', 'So sánh'])
    with recognize:
        render_recognize_tab(backend, fixture_mode, mapping, backend_notice, backend_error)
    with compare:
        render_compare_tab()


if __name__ == '__main__':
    main()
