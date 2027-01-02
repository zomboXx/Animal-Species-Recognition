# T1 pilot — minh chứng cho review issue #2

Đây là snapshot đo trên GTX 1650 4 GB, Python 3.12.10, torch 2.6.0+cu124 / torchvision 0.21.0+cu124. Mã do Codex chuẩn bị theo yêu cầu Phát; chưa xác nhận đóng góp cá nhân hoặc rà chéo/vấn đáp.

## Dữ liệu và phương pháp

- Manifest v2 giữ nguyên 26.178 ảnh, split 18.307 train / 3.941 validation / 3.930 test. Run này chỉ lấy **1.000 train và 200 validation**, cân bằng 100/20 ảnh mỗi lớp, seed42; ID `path`, chọn theo SHA-256(seed:path). Danh sách mẫu và checksum ảnh có trong hai file selection CSV.
- P1 dùng `prepare_view` nguyên trạng từ PR #4, commit c56d699a0dd514be502a3b3e6160ec880d321e2d. Đóng băng backbone MobileNetV2 IMAGENET1K_V2, pooling 1280 chiều, chỉ học Linear(1280,10) với CE/Adam, batch32, LR0,001, 10 epoch. Chọn epoch10 theo validation CE nhỏ nhất.
- Không giải mã ảnh test; chưa full-data validation, T0/T2/T3 hoặc so sánh cải thiện so với pilot HOG khác tập con.

## Kết quả validation pilot

| Chỉ số | Giá trị |
|---|---:|
| Accuracy | **0,960000 = 192/200** |
| Macro Precision | 0,9612842713 |
| Macro Recall | 0,9600000000 |
| Macro F1 | 0,9600686990 |

[Config](config.json) · [Môi trường](environment.json) · [Kết quả](result.json) · [Lịch sử học](history.csv) · [Dự đoán từng ảnh](predictions.csv) · [Confusion matrix](confusion_matrix.csv).

![Loss và Accuracy theo epoch](learning_curves.png)

[Train selection](train_selection.csv) · [Validation selection](validation_selection.csv) · [Provenance khi train](provenance.json) · [Metadata bundle](bundle_metadata.json).

## Kiểm tra và thời gian

- [33 kiểm backend](backend_checks.json) và [12 kiểm scaffold/AppTest](scaffold_checks.json) đã qua trên checkout phát triển. Kiểm trực tiếp/load cùng mô hình cho sai lệch score0; CPU reload so với GPU validation tối đa4,172325e-7. Kết quả kiểm riêng trên cây PR được ghi vào PR sau khi chạy, không coi snapshot này là CI GitHub.
- Kiểm xác nhận backbone sau học giống pretrained, BatchNorm không đổi, eval/no_grad/frozen, normalization đúng weights, EXIF/alpha, save/load, hợp đồng Prediction, metrics tính lại từ CSV, danh sách mẫu xác định và lỗi bundle/CLI. Đã sửa lỗi UTF-8 khi redirect CLI trên Windows.
- [Timing máy](timing.json): trainer24,1571063 giây, trong đó trích feature train18,977174s, validation3,218465s, học head0,738955s. Không gồm cài thư viện/tải pretrained weights; không phải giờ công Phát.
- Cửa sổ ghi nhận Codex 03:09:17–13:49:20 ngày02/01/2027 (+07) có khoảng không quan sát03:18:40–13:48:43; không tính là làm việc liên tục. Giờ công cá nhân chưa được xác nhận.
- Sau pilot có sửa cách báo lỗi loader và UTF-8 CLI; logic extractor/trainer/preprocessing không đổi. Provenance giữ hash mã tại thời điểm train, commit PR ghi mã cuối cùng.

## Tái chạy và bàn giao

Xem [CNN_BASELINE.md](../../../docs/CNN_BASELINE.md) để cài DL, tải ImageNet weights tường minh, train, predict và check. Cần dataset gốc theo [data/README.md](../../../data/README.md). Seed không bảo đảm kết quả giống từng bit giữa thiết bị/phiên bản.

**Không đưa bundle hoặc dataset vào Git.** Bundle đã đo nằm cục bộ tại `artifacts/runs/T1-pilot/bundle.pt` (9.172.288 byte), SHA-256 `14fb5eb5583986165ae38ad5c5ed4d03c1235ef2f5d7e4ff5fc4d46bdf10a4f3`. Chưa có URL tải công khai cho bundle đã học; người nhận có thể tái tạo bằng lệnh train hoặc nhận bundle qua kênh bàn giao được Phát duyệt. Pretrained ImageNet weights và trained bundle là hai file khác nhau.

Backend load file bundle cục bộ, không tải weights khi mở app. UI nhận `Prediction` và phải truyền PIL gốc còn EXIF/alpha; PR #5 hiện chuyển RGB trước backend nên còn điểm tích hợp phải sửa. Giao diện model thật chưa kiểm trong trình duyệt. PR này không merge PR #4/#5, không đổi contracts.py, không hoàn tất T0/T2/T3/test và không tự đóng issue.
