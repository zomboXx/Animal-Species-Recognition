# Thiết kế giao thức Ablation (G1-C)

> **Trạng thái:** Bản thiết kế giao thức (chưa chạy huấn luyện hoặc đo kiểm CNN/LBP thật). Tài liệu này chốt ma trận thí nghiệm, biến kiểm soát, quy tắc chọn mô hình và các giới hạn phương pháp luận để nhóm dùng thống nhất khi chạy ở Ngày 3–4.

## 1. Mục tiêu và câu hỏi thực nghiệm

Dự án giải bài toán phân loại 10 loài động vật **Animals-10** (một nhãn/ảnh) theo định hướng phương án v3: dùng **MobileNetV2 pretrained đóng băng** kết hợp so sánh tiền xử lý và nhánh đặc trưng kết cấu **LBP** do nhóm tự trích xuất.

Chuỗi cấu hình dự kiến trong `configs/experiments.toml` gồm `T0`, `T1`, `T2`, `T3` nhằm trả lời ba câu hỏi tách biệt:

1. **Tác động của tiền xử lý (`T0` vs `T1`):** Kéo giãn trực tiếp về `224x224` (`P0`) so với giữ tỷ lệ bằng resize cạnh ngắn `232` rồi center crop `224x224` (`P1`) ảnh hưởng thế nào đến hiệu năng phân loại?
2. **Tác động của nhánh đặc trưng LBP đơn tỉ lệ (`T1` vs `T2`):** Bổ sung vector uniform LBP (`P=8, R=1`, lưới `4x4`, `160` chiều) vào đặc trưng CNN `1280` chiều có cải thiện kết quả trên tập `validation` so với chỉ dùng CNN (`T1`) hay không?
3. **Ablation đa tỉ lệ LBP (`T2` vs `T3`):** Mở rộng bán kính từ `R=(1,)` (`160` chiều) lên `R=(1, 2)` (`320` chiều) trên cùng tiền xử lý `P1` có mang lại thông tin bổ sung hữu ích hay làm tăng nhiễu/chi phí tối ưu?

---

## 2. Thành phần giữ nguyên và thành phần thay đổi

### 2.1. Thành phần giữ nguyên (Controlled / Fixed Factors)

Theo `configs/experiments.toml` và `docs/INTERFACES.md`, tất cả các lần chạy `T0`–`T3` phải giữ cố định:

| Thành phần | Giá trị cố định | Nguồn quy định |
|---|---|---|
| Tập dữ liệu & Split | Manifest v2 (`data/metadata/manifest.csv`): `train=18.307`, `validation=3.941`, `test=3.930` (tổng `26.178` ảnh sạch) | `data/metadata/dataset_summary.json` |
| ID mẫu ổn định | Cột `path` (ghép cache/đặc trưng theo `path`, không ghép mù theo thứ tự dòng) | `docs/INTERFACES.md` |
| Mapping lớp | 10 lớp chuẩn (`data/metadata/class_mapping.json`) | `data/metadata/class_mapping.json` |
| Seed ngẫu nhiên | `seed = 42` | `configs/experiments.toml` |
| Backbone CNN | `mobilenet_v2`, weights `IMAGENET1K_V2`, `freeze_backbone = true` (`1280` chiều, `eval/no_grad`) | `configs/experiments.toml`, `src/animallens/cnn.py` |
| Chuẩn hóa ảnh CNN | Thực hiện đúng 1 lần theo chuẩn của weights sau bước `prepare_view`, không crop lần hai | `docs/INTERFACES.md` |
| Cấu hình head & tối ưu khởi đầu | Linear head 10 lớp, `epochs = 10`, `batch_size = 64`, `optimizer = Adam`, `learning_rate = 0.001` *(Phát xác nhận trước trên pilot/validation trước khi chốt test)* | `configs/experiments.toml` |
| Thông số trích LBP | `lbp_points = 8` (uniform), `lbp_grid = 4` (`4x4` ô, `10` bin/ô -> `160` chiều/bán kính) | `configs/experiments.toml`, `src/animallens/texture.py` |

### 2.2. Ma trận biến thiên (`T0`–`T3`)

| Run ID | Chính sách tiền xử lý (`policy`) | Bán kính LBP (`lbp_radii`) | Số chiều đầu vào linear head | Vai trò trong ablation |
|---|---|---|---|---|
| `T0` | `P0`: EXIF/alpha -> RGB -> kéo giãn `224x224` | `[]` (không dùng LBP) | `1280` | So sánh tiền xử lý với `T1` |
| `T1` | `P1`: EXIF/alpha -> RGB -> cạnh ngắn `232`, center crop `224x224` | `[]` (không dùng LBP) | `1280` | Baseline CNN chuẩn & mốc đối chiếu LBP |
| `T2` | `P1` (dùng chung `PreparedView` với CNN) | `[1]` (`160` chiều LBP) | `1280 + 160 = 1440` | Kiểm tra nhánh bổ sung LBP đơn tỉ lệ |
| `T3` | `P1` (dùng chung `PreparedView` với CNN) | `[1, 2]` (`320` chiều LBP) | `1280 + 320 = 1600` | Ablation LBP đa tỉ lệ so với `T2` |

---

## 3. Quy trình thực nghiệm, lựa chọn mô hình và báo cáo kết quả

1. **Dùng chung pipeline tiền xử lý:** Cả huấn luyện, đánh giá và suy luận trên app Streamlit đều gọi cùng `prepare_view` của Đại (`src/animallens/preprocessing.py`) và `lbp_features` (`src/animallens/texture.py`).
2. **Chống rò rỉ dữ liệu (Data Leakage Prevention):**
   - Không chia lại manifest v2 (đã tách trùng đường dẫn, `sha256` và `group_id` giữa 3 split).
   - Mọi phép biến đổi có học tham số (ví dụ chuẩn hóa/scaling vector ghép CNN+LBP ở `T2`/`T3`) chỉ được **fit trên `train`** rồi lưu vào bundle để áp dụng lên `validation`, `test` và ảnh tải lên ở UI.
3. **Vai trò của `validation` và `test`:**
   - Tập `validation` (`3.941` ảnh) dùng để theo dõi quá trình học, chọn checkpoint và so sánh chọn cấu hình thắng cuộc giữa `T0`–`T3`.
   - Tập `test` (`3.930` ảnh) **tuyệt đối không dùng để chọn tham số hoặc chọn mô hình**; chỉ chạy đánh giá sau khi đã khóa lựa chọn trên `validation`.
4. **Định dạng đầu ra chuẩn (`RunResult`):**
   - Mỗi lần chạy thật xuất file `artifacts/runs/<run_id>/result.json` cùng `predictions.csv`, config và thông tin checkpoint nguồn.
   - Các chỉ số `accuracy`, `macro_precision`, `macro_recall`, `macro_f1` lưu dưới dạng **tỷ lệ trong `[0, 1]`** (ví dụ `0.85`, không ghi `85` như phần trăm để tránh lỗi kiểm tra hợp đồng).
   - `evidence_kind` phải là `'measured'`. Dữ liệu kiểm thử giao diện (`fixture`) bị chặn ở cả `RunResult`/`read_results` lẫn tab So sánh của UI.
   - Ngoài bảng tổng hợp, khi chạy thật ở Ngày 3–4 cần trích xuất thêm **confusion matrix** và phân tích các cặp lớp nhầm lẫn trên `validation`/`test`.

---

## 4. Giới hạn phương pháp luận bắt buộc phải nêu

Khi đọc và biện luận kết quả ablation, báo cáo và phần trả lời vấn đáp phải nêu rõ các giới hạn sau:

1. **Số chiều đầu vào và kích thước linear head khác nhau (`1280` vs `1440` vs `1600`):**
   - Linear head của `T1` có `1280 x 10 + 10 = 12.810` tham số, trong khi `T2` có `14.410` và `T3` có `16.010` tham số.
   - Do tất cả cấu hình dự kiến dùng chung một bộ siêu tham số tối ưu (`Adam`, `lr=0.001`, `epochs=10`, `batch_size=64`), chênh lệch điểm số giữa `T1`, `T2`, `T3` không chỉ phản ánh thông tin kết cấu LBP mà còn chịu ảnh hưởng từ **tính chất tối ưu trên không gian nhiều chiều hơn** và **tỷ lệ thang đo (scale)** giữa đặc trưng CNN với histogram LBP. Vì vậy, việc chuẩn hóa đặc trưng (fit trên `train`) cần được ghi rõ trong cấu hình/bundle.
2. **Backbone MobileNetV2 bị đóng băng (`freeze_backbone = true`):**
   - Trọng số trích đặc trưng CNN lấy từ `IMAGENET1K_V2` và không cập nhật trong lúc train head. Nhóm không nhận đóng góp tự thiết kế hay tự học các bộ lọc tích chập của MobileNetV2; phần đóng góp xử lý ảnh của nhóm nằm ở thiết kế tiền xử lý `P0`/`P1`, nhánh đặc trưng thủ công `LBP`, cách ghép/chuẩn hóa và giao thức đánh giá.
3. **Giới hạn của tập dữ liệu Animals-10 (Manifest v2):**
   - Giữ lại `677` nhóm ứng viên gần trùng trong từng split; tách theo nhóm nên tỷ lệ `train/val/test` là xấp xỉ theo số lượng ảnh; difference hash không đảm bảo loại bỏ 100% ảnh gần trùng.
   - Dataset chứa cả ảnh chụp thực tế và một số hình minh họa, cần giữ nhận định này khi phân tích lỗi.
4. **Không so trực tiếp với pilot HOG Ngày 1:**
   - Pilot M0 HOG/LinearSVC (`day01_m0_pilot_reviewed`, `1.000` train / `200` validation, Accuracy `0.205`) chạy trên tập con nhỏ và đặc trưng khác, chỉ dùng làm mốc lịch sử/khởi đầu, **không** so trực tiếp như một bước ablation trên cùng điều kiện với CNN full-data.
5. **Ý nghĩa của điểm suy luận trên UI:**
   - Softmax score trên ảnh đơn lẻ là độ tin cậy tương đối theo phân phối đầu ra của mô hình, **không phải** độ chính xác (`Accuracy`) của ảnh đó.
