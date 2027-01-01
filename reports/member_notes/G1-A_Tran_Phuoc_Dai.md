# G1-A · Tiền xử lý ảnh và trích đặc trưng LBP

**Trần Phước Đại** · [Issue #1](https://github.com/zomboXx/Animal-Species-Recognition/issues/1) · Hạn cuối Ngày 2 · Chờ rà chéo

## Nhật ký và phân công

- **Thời gian cá nhân** · Chưa có giờ bắt đầu và kết thúc thực tế do Đại xác nhận. Mốc commit `3c43b30` là 14:41:24 ngày 01/01/2027 (UTC+7). Mốc này chỉ ghi nhận thao tác Git.
- **Giờ máy** · Script tải dữ liệu chạy từ 14:11:25,672 đến 14:11:34,511 ngày 01/01/2027 (UTC+7), mất 8,841 giây theo `artifacts/evidence/dataset_download.json` trên máy Đại. Không quy đổi thành giờ công.
- **Đại đã thực hiện** · Thiết lập môi trường, chạy kiểm tra bộ khung và tải dữ liệu, thử EXIF, kiểm tra đầu ra RGB 224×224 trên ảnh thật, xem hình so sánh P0/P1, commit và push phần preprocessing.
- **Nhận từ bộ khung** · Manifest v2, mapping, script tải dữ liệu, hợp đồng `PreparedView` và `TextureFeatures` cùng chữ ký hai hàm.


## Tái tạo minh chứng

Nhánh `feature/g1-a-preprocessing-lbp`. Commit `3c43b30` chứa preprocessing. Lúc tạo hình, LBP và minh chứng nằm trong thư mục làm việc, chưa có commit riêng. [Cấu hình](../figures/g1_a/config.json) lưu dòng manifest, SHA-256 của ảnh, metadata và mã nguồn, phiên bản thư viện, thông số và tần suất từng bin.

Từ thư mục gốc, dùng Git Bash với môi trường dự án đã cài và ảnh đã tải. Lệnh sau chạy kiểm tra rồi tạo lại hai PNG và JSON trong `reports/figures/g1_a/`.

```bash
./.venv/Scripts/python.exe scripts/visualize_g1_a.py
```

[Script tái tạo](../../scripts/visualize_g1_a.py) · [Tiền xử lý](../../src/animallens/preprocessing.py) · [LBP](../../src/animallens/texture.py)

## Nội dung đề xuất cho báo cáo

### Dữ liệu

[Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) gồm 10 lớp động vật. Manifest v2 có 26.178 đường dẫn duy nhất, gồm 18.307 ảnh train, 3.941 ảnh validation và 3.930 ảnh test. Nhóm dùng `path` làm ID và giữ nguyên cách chia. Minh chứng dùng một ảnh lớp dog thuộc train, có SHA-256 khớp manifest.

`data/raw/raw-img/cane/OIP---_cJbI6Ei26w5bW1urHewHaCf.jpeg`

### Tiền xử lý

Hàm `prepare_view` chỉnh hướng theo EXIF, ghép vùng trong suốt lên nền trắng và chuyển sang RGB. Cả hai phương pháp dùng nội suy song tuyến tính. CNN và LBP nhận cùng vùng ảnh 224×224. Bước chuẩn hóa đầu vào CNN do nhánh CNN đảm nhiệm.

![Ảnh gốc 300×101 và hai cách đưa về 224×224](../figures/g1_a/preprocessing.png)

**Hình 1.** P0 giữ cả ba con chó nhưng làm chúng trông hẹp hơn do hệ số co giãn hai chiều khác nhau. P1 giữ tỉ lệ, đưa ảnh về 689×232 rồi cắt giữa 224×224. Con chó ở giữa giữ được hình dáng, còn hai con ở hai bên bị cắt khỏi khung.

### Đặc trưng kết cấu

Ảnh P1 được chuyển sang ảnh xám 8 bit bằng Pillow `convert('L')`. Với mỗi bán kính R, thuật toán phản chiếu biên ảnh, lấy 8 điểm trên đường tròn quanh mỗi pixel và nội suy song tuyến tính ở tọa độ không nguyên. Mỗi điểm có độ sáng lớn hơn hoặc bằng tâm nhận bit 1, các điểm còn lại nhận bit 0. Sau khi tính mã trên toàn ảnh, thuật toán loại phần đệm và chia bản đồ thành 4×4 ô, mỗi ô 56×56 pixel.

Mỗi histogram có 10 bin. Mỗi tần số đếm được chia cho 3.136 pixel trong ô để tổng bằng 1. Ghép theo bán kính, hàng, cột và bin tạo vector float32 dài 160 với R=1 hoặc 320 với R=1 và R=2.

![Ảnh P1, ảnh xám, hai bản đồ LBP và histogram trung bình](../figures/g1_a/lbp.png)

**Hình 2.** Histogram minh họa là trung bình 16 ô. Vector đầu ra vẫn giữ riêng từng ô. Trên mẫu này, tần suất bin 4 giảm từ 36,34% xuống 23,75% khi tăng R từ 1 lên 2. Bin 9 tăng từ 3,88% lên 10,59%. Đây là quan sát trên một ảnh, chưa đánh giá độ chính xác phân loại.

## Kiểm tra và vấn đáp

- **Kết quả chạy script của Codex** · PASS. Đã đối chiếu split, ID và nhãn theo thư mục, kiểm tra hướng EXIF, alpha bằng 0 và 128, ảnh gốc giữ nguyên hướng và kích thước, Pillow từ chối dữ liệu hỏng khi mở. P0/P1 đạt RGB 224×224. Vector hữu hạn, đúng kiểu và số chiều, tổng từng ô bằng 1. Bản đồ uint8 nằm trong khoảng 0–9.
- **Giới hạn** · Một ảnh thật và các đầu vào tổng hợp. Chưa giải mã toàn bộ dataset, chưa kiểm tra giao diện xử lý file lỗi hay đánh giá CNN.
- **Bài tự luyện** · Với tâm 100 và tám giá trị sau lấy mẫu theo vòng tròn là 80, 120, 130, 115, 105, 90, 70, 85, ta được `01111000`. Có hai lần đổi bit khi xét cả vòng và bốn bit 1 nên mã là 4. Mẫu có tối đa hai lần đổi bit được xếp theo số bit 1 từ 0 đến 8. Mọi mẫu còn lại vào bin 9, tổng cộng 10 bin.
- **Chờ Đại tự xác nhận** · Giải thích sự khác nhau giữa P0 và P1, tự tính một mã LBP và nêu lý do dùng 10 bin. Chưa ghi nhận câu hỏi nào đã qua vấn đáp.
- **Rà chéo** · Chờ Nguyễn Đức Phát và Lê Cao Việt Tín kiểm tra cách gọi, chạy lại và hỏi chéo. G1-A chưa nghiệm thu.
