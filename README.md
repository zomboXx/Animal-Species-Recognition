# AnimalLens — bộ khung cho nhóm 3 người

Phân loại 10 loại động vật Animals-10. Hướng triển khai: MobileNetV2 pretrained đóng băng, so sánh tiền xử lý và nhánh LBP. **Đây là bộ khung do Codex chuẩn bị để bàn giao, chưa có CNN đã huấn luyện.** Các hàm thuật toán để TODO có người phụ trách; tạo file không đồng nghĩa hoàn thành task cá nhân.

## Chạy bộ khung

Windows, Python 3.12. Mở PowerShell ngay thư mục chứa file README này:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Máy Phát hiện đã có .venv: chỉ cần chạy lệnh cuối. Máy khác cần tải các gói thư viện, không cần cài PyTorch hoặc tải dataset chỉ để mở khung UI. Nếu PowerShell hỏi quyền Activate.ps1, không cần activate: gọi đường dẫn python.exe như trên.

Kiểm tra hợp đồng và app:

```powershell
.\.venv\Scripts\python.exe scripts/check_scaffold.py
.\.venv\Scripts\python.exe scripts/train_cnn.py --run T1 --show-config
```

App mặc định báo chưa có model, không sinh nhãn giả. Bật **Chế độ kiểm thử giao diện** rồi bấm **Kiểm tra kết nối** để kiểm adapter bằng dữ liệu cố định có nhãn kiểm thử; không phải kết quả nhận dạng/Accuracy. Lệnh train hiện dừng với thông báo chưa triển khai; không tạo checkpoint giả.

## Mỗi người mở file nào?

| Người | Bắt đầu tại | Việc tiếp theo |
|---|---|---|
| Đại | src/animallens/preprocessing.py, texture.py | Làm prepare_view trước, thông báo bàn giao; rồi LBP |
| Phát | src/animallens/cnn.py, inference.py, scripts/train_cnn.py | Cài/kiểm PyTorch, làm extractor/trainer và nạp model thật |
| Tín | app.py, src/animallens/contracts.py | Hoàn thiện UI/adapter, các luồng lỗi và thiết kế ablation |

Đầu vào/đầu ra đã ghi ở [INTERFACES.md](docs/INTERFACES.md). Các hàm đang để trống đều báo NotImplementedError và ghi người cần làm. Các module images/features/modeling/config cũ thuộc pilot HOG, không phải pipeline CNN mới.

- [Đại: issue #1](https://github.com/zomboXx/Animal-Species-Recognition/issues/1)
- [Phát: issue #2](https://github.com/zomboXx/Animal-Species-Recognition/issues/2)
- [Tín: issue #3](https://github.com/zomboXx/Animal-Species-Recognition/issues/3)

Sau khi nhận bộ khung, cả ba bắt đầu được. Phát chỉ chờ Đại bàn giao prepare_view để chạy baseline chính thức; trong lúc chờ làm môi trường/trainer. Tín làm UI bằng fixture được ghi rõ, không chờ model. Tích hợp model thật và ablation thật làm ở đợt sau.

## Dữ liệu và thí nghiệm

Manifest v2/mapping/review nằm trong data/metadata. Tổng 26.178 ảnh: train 18.307 / validation 3.941 / test 3.930. Cột path là ID mẫu, giữ nguyên split/mapping. Ảnh/ZIP không đi kèm bộ khung. Nguồn: https://www.kaggle.com/datasets/alessiocorrado99/animals10 .

Nếu tải lại:

```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
```

Đối chiếu hướng dẫn trong data/README.md; không chạy audit/split để ghi đè manifest v2. Phát có ảnh đã tải sẵn trên máy, có thể bàn giao riêng. Tạo fixture không thay thế việc lấy dataset thật.

configs/experiments.toml định nghĩa T0/T1/T2/T3; đây là cấu hình dự kiến. Chỉ dùng validation chọn tham số/checkpoint; test đánh giá sau khi khóa lựa chọn. artifacts/runs/<run_id>/result.json chỉ chứa kết quả đo thật theo RunResult. Chưa có kết quả CNN trong khung này.

## Phần dành riêng cho Phát

PyTorch là phụ thuộc tùy chọn, chưa được cài/kiểm CUDA trong bước tạo khung. Chọn cặp torch/torchvision và lệnh phù hợp từ https://pytorch.org/get-started/locally/ . Có thể cài nhóm phụ thuộc qua `python -m pip install -e ".[dl]"` bằng Python của .venv; lệnh mặc định không cam kết có CUDA. Ghi lại phiên bản/driver và batch khả thi trước khi train. Khung không tự tải pretrained weights khi mở UI.

## Báo cáo và thời gian

Mỗi người viết ghi chú vào reports/member_notes/ theo [mẫu](reports/member_notes/TEMPLATE.md), ghi task/commit/lệnh chạy/minh chứng/đoạn báo cáo và thời gian thực. Dùng [hướng dẫn worklog](docs/WORKLOG_GUIDE.md); thời gian Codex, giờ máy và giờ công thành viên tách riêng. Không lấy khung Codex làm thành quả đã nghiệm thu của mình.

## Pilot trước đây

App HOG cũ được giữ ở legacy/app_hog_pilot.py; chạy bằng Streamlit nếu muốn xem lại. Pilot 1.000 train/200 validation không so trực tiếp với CNN full-data. Kế hoạch cũ và báo cáo lịch sử trong workspace chỉ phục vụ tham khảo; xem [trạng thái](docs/PROJECT_STATE.md) và [task](docs/TASKS.md) để tiếp nối.
