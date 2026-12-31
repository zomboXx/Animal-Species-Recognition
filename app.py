"""Minimal CNN-era UI scaffold. Tín owns further UI work in issue #3."""
from pathlib import Path
from io import BytesIO
from PIL import Image, UnidentifiedImageError
import pandas as pd
import streamlit as st
from animallens.inference import FixturePredictor, UnavailablePredictor
from animallens.experiments import read_results

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='AnimalLens', layout='wide')
st.title('AnimalLens')
st.caption('Bộ khung phát triển — chưa có mô hình CNN đã huấn luyện.')
fixture_mode = st.sidebar.checkbox('Chế độ kiểm thử giao diện', value=False)
if fixture_mode:
    st.warning('Dữ liệu kiểm thử cố định, không phải kết quả nhận dạng ảnh.')
backend = FixturePredictor() if fixture_mode else UnavailablePredictor()
recognize, compare = st.tabs(['Nhận dạng', 'So sánh'])


def show_prediction(result):
    if result.status == 'unavailable':
        st.info(result.message)
        return
    st.warning(result.message) if result.status == 'fixture' else st.success(result.label)
    st.dataframe(pd.DataFrame([{'Nhãn': s.label, 'Điểm': s.score} for s in result.top_k]), hide_index=True)
    st.caption('Softmax score không phải độ chính xác của từng ảnh.')
    # TODO Tín: label mapping, real stage images and latency from actual backend.


with recognize:
    uploaded = st.file_uploader('Chọn ảnh JPG hoặc PNG', type=['jpg', 'jpeg', 'png'])
    if st.button('Nhận dạng'):
        if uploaded is None:
            st.warning('Hãy chọn ảnh trước.')
        else:
            try:
                with Image.open(BytesIO(uploaded.getvalue())) as image:
                    image.load()
                    preview = image.convert('RGB').copy()
                st.image(preview, caption='Ảnh tải lên (xem trước)', width=320)
                show_prediction(backend.predict(preview))
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                st.error('Không đọc được ảnh. Hãy chọn một ảnh JPG/PNG hợp lệ.')
    if fixture_mode and st.button('Kiểm tra kết nối'):
        show_prediction(backend.predict(Image.new('RGB', (8, 8))))
        st.caption('Kiểm tra adapter bằng ảnh tổng hợp; không phải thí nghiệm trên dataset.')
    if not fixture_mode:
        st.info('Chưa có model. Phát sẽ cung cấp bộ dự đoán; Đại cung cấp bước xử lý ảnh chung.')

with compare:
    try:
        results = read_results(ROOT/'artifacts/runs')
        if results:
            st.dataframe(pd.DataFrame([{'Run': r.run_id, 'Split': r.split, 'Số ảnh': r.n_samples,
                                       'Accuracy': r.accuracy, 'Macro F1': r.macro_f1} for r in results]), hide_index=True)
        else:
            st.info('Chưa có kết quả thí nghiệm CNN. Bảng chỉ xuất hiện khi có kết quả đo thật.')
    except (OSError, ValueError, TypeError) as exc:
        st.error(f'Không đọc được kết quả: {exc}')
    # TODO Tín: complete UI and ablation protocol; no invented experiment numbers.
