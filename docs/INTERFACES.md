# Đầu vào / đầu ra dùng chung

Đây là hợp đồng chung. Bản cục bộ đã có `prepare_view` nhận từ PR #4 và backend T1 train/load/predict thật; LBP và giao diện hoàn chỉnh còn ở các nhánh bàn giao riêng. Đổi hợp đồng phải báo cả ba. Cách dùng bundle và các giới hạn pilot xem [CNN_BASELINE.md](CNN_BASELINE.md).

| Người | File | Phần cần làm |
|---|---|---|
| Đại | src/animallens/preprocessing.py | prepare_view(PIL.Image, P0/P1) -> PreparedView(rgb, stages, policy) |
| Đại | src/animallens/texture.py | lbp_features(PreparedView, radii) -> TextureFeatures(vector, maps) |
| Phát | src/animallens/cnn.py | extractor frozen 1280 chiều, trainer head |
| Phát | src/animallens/inference.py | load_predictor(bundle_path), backend thật theo Predictor |
| Tín | app.py | Hoàn thiện UI, lỗi input, ảnh trung gian, adapter và ablation |
| Cả nhóm | src/animallens/contracts.py | Prediction, Score, RunResult: cấu trúc đã có để làm độc lập |

PreparedView.rgb là PIL RGB 224x224. `stages` dùng original_rgb và view_rgb. Đại xử lý EXIF/alpha trước resize; P0 kéo giãn 224; P1 cạnh ngắn 232 rồi center crop 224. CNN và LBP phải dùng cùng view. Phát chỉ đổi sang tensor và normalize theo weights, không crop lần hai.

UI truyền ảnh gốc còn EXIF/alpha vào `predict`, dùng bản chuyển RGB riêng để xem trước. `load_predictor` nhận đường dẫn **file** `bundle.pt`, không phải thư mục; không tải pretrained weights. `device='cpu'` là mặc định, có thể chọn `cuda` tường minh. T1 pilot trả `model_role='T1-pilot'`; không dùng tên này để suy ra kết quả test. Chữ ký gọi cũ vẫn dùng được.

LBP: P=8 uniform, grid 4x4, 10 bin/ô. R=(1,) -> 160 chiều; R=(1,2) -> 320 chiều. T2/T3 ghép với CNN 1280 chiều; chuẩn hóa học từ train nếu có, ghi vào bundle.

Prediction có status ok/unavailable/fixture; label; top_k gồm Score(label, score); score_type softmax/decision/none; elapsed_ms; stages; model_role; message. Unavailable không được có nhãn/score. Fixture chỉ phục vụ UI, không đưa vào thực nghiệm. Softmax score không phải Accuracy của ảnh.

RunResult dùng tỷ lệ 0-1: accuracy, macro_precision, macro_recall, macro_f1; cùng run_id, split, n_samples, config, elapsed_ms, evidence_kind. Mỗi run thật xuất artifacts/runs/<run_id>/result.json; lưu predictions.csv/config/checkpoint nguồn kèm theo. Bộ đọc không chấp nhận fixture làm kết quả thực nghiệm.

Manifest v2 hiện có cột path làm image_id; giữ nguyên đường dẫn tương đối, mapping và split. Cache CNN/LBP phải ghép theo path, kiểm manifest/config signature, không ghép mù theo dòng. Test không chọn tham số.
