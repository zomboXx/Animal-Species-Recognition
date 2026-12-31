"""Day-1 Streamlit skeleton using the shared image pipeline and optional pilot bundle."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st

from animallens.config import Config
from animallens.features import extract_features
from animallens.modeling import load_bundle, predict_image

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title='AnimalLens', layout='wide')
st.title('AnimalLens')
st.caption('Nhận dạng động vật và xem quá trình xử lý ảnh')
recognize, compare = st.tabs(['Nhận dạng', 'So sánh phương pháp'])


@st.cache_resource
def cached_bundle(path, modified_ns):
    return load_bundle(path)


@st.cache_data
def example_images(path, modified_ns):
    manifest = pd.read_csv(path)
    return manifest[manifest.split == 'train'].groupby('label', sort=True).first()[['path', 'label_vi']].to_dict(orient='index')


with recognize:
    uploaded = st.file_uploader('Chọn ảnh JPG hoặc PNG', type=['jpg', 'jpeg', 'png'])
    manifest_path = ROOT/'data/metadata/manifest.csv'
    examples = example_images(str(manifest_path), manifest_path.stat().st_mtime_ns) if manifest_path.exists() else {}
    selected = st.selectbox('Hoặc chọn ảnh mẫu', ['Không dùng ảnh mẫu', *examples],
                            format_func=lambda x: f"{examples[x]['label_vi']} (ảnh minh họa từ train)" if x in examples else x)
    model_path = ROOT/'artifacts/models/m0_pilot.joblib'
    bundle = cached_bundle(str(model_path), model_path.stat().st_mtime_ns) if model_path.exists() else None
    if bundle:
        st.info('Bản Ngày 1 dùng M0 pilot: mô hình thử tính khả thi, chưa phải mô hình cuối.')
    else:
        st.info('Chưa có mô hình đã huấn luyện. Hiện có thể xem quá trình trích đặc trưng.')
    if st.button('Phân tích ảnh'):
        source = uploaded if uploaded is not None else ROOT/examples[selected]['path'] if selected in examples else None
        if source is None:
            st.warning('Hãy tải ảnh lên hoặc chọn một ảnh mẫu.')
        else:
            try:
                if hasattr(source, 'seek'):
                    source.seek(0)
                if bundle:
                    result = predict_image(source, bundle, visualize=True)
                    stages = result['stages']
                    names = {entry['label']: entry['label_vi'] for entry in bundle['class_mapping']}
                    st.success(f"Dự đoán: {names.get(result['label'], result['label'])}")
                    st.write(f"Thời gian xử lý và tạo trực quan: {result['wall_ms']:.1f} ms")
                    st.caption('Điểm quyết định của SVM không phải xác suất hoặc độ chính xác của ảnh.')
                    st.dataframe(pd.DataFrame({'Loại': result['decision_scores'].keys(), 'Điểm quyết định': result['decision_scores'].values()}).sort_values('Điểm quyết định', ascending=False), hide_index=True)
                else:
                    _, stages = extract_features(source, Config(), visualize=True)
                with st.expander('Xem quá trình xử lý', expanded=True):
                    keys = [('original', 'Ảnh gốc'), ('resized_rgb', 'Resize'), ('gray', 'Ảnh xám'), ('hog', 'HOG')]
                    for column, (key, title) in zip(st.columns(4), keys):
                        image = stages[key]
                        if key == 'hog':
                            image = image / max(float(np.max(image)), 1e-12)
                        column.image(image, caption=title, clamp=True)
            except (OSError, ValueError) as exc:
                st.error(f'Không xử lý được ảnh: {exc}')

with compare:
    st.write('Đối chiếu phương pháp trên các split được ghi rõ trong kết quả thực nghiệm.')
    pilot = ROOT/bundle['metadata']['results'] if bundle else ROOT/'artifacts/evidence/no_pilot/results.json'
    if pilot.exists():
        result = json.loads(pilot.read_text(encoding='utf-8'))
        st.warning('Hiện mới có validation trên tập con pilot. Chưa có kết quả test hoặc so sánh M1/M2.')
        st.dataframe(pd.DataFrame([{'Phương pháp': 'M0 pilot', 'Số ảnh train': result['train_images'],
                      'Số ảnh validation': result['validation_images'], 'Accuracy': result['validation_accuracy'],
                      'Macro F1': result['validation_macro_f1']}]), hide_index=True)
    else:
        st.info('Kết quả thực nghiệm sẽ xuất hiện sau khi chạy pilot và các thí nghiệm chính.')
    st.caption('Robustness, M1/M2 và bảng test cuối được triển khai ở các ngày tiếp theo.')
