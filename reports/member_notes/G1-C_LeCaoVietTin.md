# Báo cáo công việc cá nhân — G1-C (Lê Cao Việt Tín)

- **Thành viên / task / issue:** Lê Cao Việt Tín (C) / `G1-C` (`D2-C-01`) / [Issue #3](https://github.com/zomboXx/Animal-Species-Recognition/issues/3)
- **Bắt đầu thực tế / kết thúc thực tế (múi giờ):** Ghi trong `logs/worklog.jsonl` (múi giờ `Asia/Ho_Chi_Minh`); thao tác trong phiên được hỗ trợ bởi agent trên workspace cục bộ, không ghi khống giờ công cá nhân ngoài phiên.
- **Giờ máy (nếu đo được, ghi riêng):** Xem `machine_runtime_seconds` trong `artifacts/evidence/scaffold_checks.json` và `artifacts/evidence/g1_c_ui_checks.json`.
- **Việc tự thực hiện và phần nhận bàn giao:**
  - **Nhận bàn giao từ bộ khung Codex (`commit 60a35d0`):** Bộ khung tối thiểu `app.py`, `src/animallens/contracts.py`, `src/animallens/inference.py`, `src/animallens/experiments.py`, `configs/experiments.toml`, `data/metadata/class_mapping.json`.
  - **Phần bổ sung cho G1-C:**
    - Hoàn thiện `app.py`: mapping nhãn Anh–Việt từ `class_mapping.json`, hiển thị thời gian suy luận `elapsed_ms` và vai trò backend, hiển thị đúng `stages` do backend cung cấp (không dựng pipeline giả), kết nối sẵn `load_predictor(bundle_path)` có bắt lỗi an toàn (`NotImplementedError`, file thiếu, bundle lỗi), kiểm tra file rỗng `0 byte` / ảnh hỏng / `Prediction` sai hợp đồng, hoàn thiện bảng so sánh `RunResult` (đủ các chỉ số `[0, 1]`, tách biệt `validation` và `test`) cùng bảng giao thức `T0`–`T3` dự kiến.
    - Viết bản thiết kế giao thức ablation tại `docs/ABLATION_PLAN.md`.
    - Bổ sung script tự kiểm `scripts/check_g1_c.py` và minh chứng `artifacts/evidence/g1_c_ui_checks.json`.
- **Commit / config / lệnh chạy:**
  - Config tham chiếu: `configs/experiments.toml`, `data/metadata/class_mapping.json`.
  - Lệnh chạy UI và kiểm tra:
    ```powershell
    .\.venv\Scripts\python.exe -m streamlit run app.py
    .\.venv\Scripts\python.exe -X utf8 scripts/check_scaffold.py
    .\.venv\Scripts\python.exe -X utf8 scripts/check_g1_c.py
    .\.venv\Scripts\python.exe -X utf8 scripts/train_cnn.py --run T1 --show-config
    ```
- **Đầu ra và đường dẫn minh chứng:**
  - `app.py`
  - `docs/ABLATION_PLAN.md`
  - `scripts/check_g1_c.py`
  - `artifacts/evidence/scaffold_checks.json`
  - `artifacts/evidence/g1_c_ui_checks.json`
- **Kiểm tra đã chạy / kết quả / lỗi còn lại:**
  - Đã chạy `scripts/check_scaffold.py` (12/12 kiểm tra) và `scripts/check_g1_c.py` (11/11 kiểm tra UI/adapter/error/`RunResult`/ablation bằng `AppTest` và dữ liệu mô phỏng).
  - **Hạn chế / chưa kiểm:** Chưa chụp ảnh/video trình duyệt trực tiếp; chưa nối model CNN thật (`load_predictor` của Phát ở `#2`) hoặc `prepare_view` / `lbp_features` thật của Đại (`#1`); chưa chạy huấn luyện hoặc ablation thật (`T0`–`T3`).
- **Đoạn báo cáo hoặc hình/bảng đã viết:**
  - Tài liệu thiết kế giao thức ablation `docs/ABLATION_PLAN.md` (ma trận biến kiểm soát và biến thiên `T0`–`T3`, quy tắc chống rò rỉ dữ liệu, chuẩn `RunResult`, và 5 giới hạn phương pháp luận gồm khác biệt số chiều `1280` / `1440` / `1600` của linear head).
  - Nguồn đã đọc đối chiếu: `README.md`, `docs/INTERFACES.md`, `docs/GITHUB_TASKS_G1.md`, `docs/PROJECT_STATE.md`, `docs/TASKS.md`, `configs/experiments.toml`, `src/animallens/contracts.py`, `src/animallens/inference.py`, `src/animallens/experiments.py`.
- **Câu hỏi đã tự giải thích / câu còn chưa hiểu:**
  - *UI gọi model thế nào?* UI không import trực tiếp PyTorch; `resolve_backend` gọi `FixturePredictor` (khi bật chế độ kiểm thử), `UnavailablePredictor` (mặc định chưa có model), hoặc `load_predictor(bundle_path)` theo protocol `Predictor.predict(image) -> Prediction`, rồi kiểm tra hợp đồng qua `validate_prediction`.
  - *Softmax score khác gì Accuracy?* Softmax score là điểm phân phối đầu ra của mô hình cho từng lớp trên một ảnh đơn lẻ, không phải tỷ lệ dự đoán đúng (`Accuracy`) trên một tập đánh giá.
  - *Dữ liệu kiểm thử (`fixture`) khác gì kết quả thật?* `FixturePredictor` luôn trả nhãn cố định (`cat` 0.6 / `dog` 0.4) không phụ thuộc nội dung ảnh, chỉ để kiểm luồng UI/adapter và bị chặn không cho vào `RunResult` (`evidence_kind != 'measured'`).
  - *Ablation `T0`–`T3` kiểm tra điều gì?* `T0` vs `T1` kiểm tra tiền xử lý `P0` vs `P1`; `T1` vs `T2` kiểm tra nhánh bổ sung LBP `R=(1,)` (`+160` chiều); `T2` vs `T3` kiểm tra LBP đa tỉ lệ `R=(1, 2)` (`+320` chiều) trên cùng `P1`, cùng split manifest v2, chọn trên `validation`, và phải ghi nhận giới hạn do số chiều/kích thước linear head tăng theo từng cấu hình.
- **Người rà chéo / kết quả nghiệm thu:** Chờ Nguyễn Đức Phát review nhánh/PR trên GitHub và kiểm tra trực quan trình duyệt của Tín trước khi đóng issue `#3`.
