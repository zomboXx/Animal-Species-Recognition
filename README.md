# AnimalLens

**Phân loại động vật trong ảnh với CNN và đặc trưng kết cấu LBP.**

AnimalLens là dự án môn Xử lý ảnh số, nghiên cứu bài toán phân loại một ảnh vào một trong 10 lớp của bộ dữ liệu Animals-10. Hướng tiếp cận là sử dụng MobileNetV2 pretrained và khảo sát việc bổ sung đặc trưng Local Binary Pattern (LBP) để đánh giá ảnh hưởng đến kết quả phân loại.

> **Đang phát triển:** đã có baseline T1 MobileNetV2 đóng băng, lệnh train/predict và bundle pilot cục bộ. Pilot dùng 1.000 ảnh train và 200 ảnh validation, đạt Accuracy 96,0% và macro F1 0,9601 trên tập con này. Chưa đánh giá test hoặc hoàn thiện pipeline CNN+LBP. Giao diện hiện tại vẫn mặc định chưa nối model thật; bundle không đi kèm Git.

## Chức năng hiện có

- Giao diện Streamlit gồm hai tab **Nhận dạng** và **So sánh**.
- Nạp ảnh JPG/PNG, xem ảnh sau khi bấm Nhận dạng và thông báo khi chưa có mô hình.
- Chế độ kiểm thử để kiểm tra cách hiển thị kết quả bằng dữ liệu cố định.
- Cấu hình thí nghiệm và metadata nhãn, train/validation/test để triển khai pipeline.
- Train head T1, lưu/nạp bundle và dự đoán ảnh thật bằng CLI/API; xem [hướng dẫn baseline](docs/CNN_BASELINE.md).

Chế độ kiểm thử không phân tích nội dung ảnh. Nhãn và điểm số hiển thị trong chế độ này không phải dự đoán của mô hình. Tab So sánh chỉ có số liệu khi đã có kết quả đo thực tế.

## Phương pháp dự kiến

Pipeline phân loại được thiết kế như sau:

```text
Ảnh đầu vào → Tiền xử lý → Trích đặc trưng → Bộ phân loại → Nhãn động vật
```

Ảnh được đưa về kích thước 224 × 224. MobileNetV2 pretrained đóng vai trò trích đặc trưng; backbone được đóng băng, chỉ huấn luyện bộ phân loại 10 lớp. Nhánh LBP mô tả kết cấu cục bộ và được khảo sát khi ghép với đặc trưng CNN.

Các cấu hình trong [experiments.toml](configs/experiments.toml):

| Cấu hình | Tiền xử lý | Đặc trưng |
|---|---|---|
| T0 | Resize kéo giãn | CNN |
| T1 | Resize giữ tỉ lệ, crop giữa | CNN — baseline |
| T2 | Như T1 | CNN + LBP bán kính 1 |
| T3 | Như T1 | CNN + LBP bán kính 1 và 2 |

T1 đã chạy pilot trên tập con; T0/T2/T3 còn là thiết kế, trainer hiện từ chối các cấu hình này. Việc bổ sung LBP cần được kiểm chứng; chưa có kết luận cấu hình nào tốt hơn.

## Công nghệ

- **Python 3.12**.
- **PyTorch/torchvision:** nền tảng CNN, là nhóm phụ thuộc tùy chọn khi chỉ chạy giao diện.
- **Pillow, OpenCV, scikit-image:** xử lý ảnh và đặc trưng.
- **NumPy, pandas, scikit-learn, matplotlib:** xử lý dữ liệu và đánh giá.
- **Streamlit:** giao diện web cục bộ.

## Cài đặt

Các lệnh dưới đây dành cho **PowerShell trên Windows**, với Python 3.12 và Git đã được cài đặt.

```powershell
git clone https://github.com/zomboXx/Animal-Species-Recognition.git
cd Animal-Species-Recognition
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

Không cần kích hoạt môi trường ảo khi gọi trực tiếp `.venv\Scripts\python.exe`. Bộ khung giao diện chạy được mà chưa cần PyTorch, dataset ảnh hoặc trọng số mô hình. Các lệnh cài đặt trên hệ điều hành khác chưa được kiểm chứng.

Để phát triển phần CNN, cài cặp PyTorch/torchvision phù hợp với CPU hoặc CUDA theo [hướng dẫn chính thức của PyTorch](https://pytorch.org/get-started/locally/).

## Chạy và sử dụng

Từ thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở địa chỉ được Streamlit hiển thị trong terminal, thường là `http://localhost:8501`.

1. Trong tab **Nhận dạng**, chọn một ảnh JPG hoặc PNG.
2. Bấm **Nhận dạng** để xem ảnh và trạng thái bộ dự đoán. Phiên bản hiện tại thông báo chưa có mô hình CNN.
3. Để xem thử cách hiển thị kết quả, bật **Chế độ kiểm thử giao diện** rồi bấm **Kiểm tra kết nối**. Dữ liệu này cố định, không phụ thuộc ảnh đã chọn.
4. Trong tab **So sánh**, xem kết quả thí nghiệm khi thư mục `artifacts/runs/` có dữ liệu đo thật. Bảng nhận biết split và số ảnh; kết quả pilot không phải đánh giá toàn bộ dataset.

### Kiểm tra bộ khung và xem cấu hình

```powershell
.\.venv\Scripts\python.exe scripts/check_scaffold.py
.\.venv\Scripts\python.exe scripts/train_cnn.py --run T1 --show-config
```

Lệnh đầu kiểm tra metadata, dữ liệu trao đổi giữa các mô-đun và ứng dụng. Lệnh thứ hai chỉ in cấu hình T1. Cài DL, chuẩn bị pretrained weights và chạy train/predict theo [CNN_BASELINE.md](docs/CNN_BASELINE.md); lệnh train không ghi đè run đã có.

## Dữ liệu

Nguồn: [Animals-10 — Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10).

Mười lớp gồm: **bướm, mèo, gà, bò, chó, voi, ngựa, cừu, nhện và sóc**.

Bộ dữ liệu gốc có 26.179 ảnh. Manifest v2 giữ **26.178 ảnh** sau rà soát và loại một bản sao sai nhãn:

| Tập dữ liệu | Số ảnh |
|---|---:|
| Train | 18.307 |
| Validation | 3.941 |
| Test | 3.930 |

Repository lưu metadata trong `data/metadata/`; ảnh gốc và file ZIP không đi kèm. Tải dữ liệu bằng:

```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
```

Xem [hướng dẫn dữ liệu](data/README.md) để đặt đúng cấu trúc thư mục. Nhãn và split được xác định trong [manifest.csv](data/metadata/manifest.csv) và [class_mapping.json](data/metadata/class_mapping.json). Cột `path` là ID để ghép đặc trưng đúng ảnh. Validation dùng chọn cấu hình; test dành cho đánh giá sau khi khóa lựa chọn.

## Cấu trúc repository

```text
app.py                       Giao diện Streamlit
src/animallens/
    preprocessing.py         Tiền xử lý ảnh
    texture.py               Đặc trưng LBP
    cnn.py                   Trích đặc trưng CNN và huấn luyện
    inference.py             Nạp mô hình và dự đoán
    contracts.py             Định dạng dữ liệu giữa các mô-đun
    experiments.py           Đọc cấu hình và kết quả
configs/                     Cấu hình thí nghiệm
scripts/                     Công cụ tải dữ liệu, kiểm tra và huấn luyện
data/metadata/               Nhãn và danh sách ảnh theo split
docs/                        Tài liệu kỹ thuật
reports/member_notes/        Ghi chú thực nghiệm
```

Chi tiết cấu trúc dữ liệu và API của các mô-đun ở [INTERFACES.md](docs/INTERFACES.md). Hướng dẫn đóng góp ở [CONTRIBUTING.md](CONTRIBUTING.md).

## Đánh giá và giới hạn

Dự án sử dụng Accuracy, macro Precision/Recall/F1 và ma trận nhầm lẫn. Pilot T1 đo trên tập con validation cân bằng 20 ảnh mỗi lớp; chưa thể suy rộng thành độ chính xác toàn dataset. Phân tích đầy đủ, test và so sánh CNN+LBP thuộc bước tiếp theo. Kiểm tra bộ khung không đo khả năng nhận dạng.

Bài toán giới hạn ở phân loại một nhãn cho toàn ảnh thuộc 10 lớp đã xác định. Thiết kế hiện tại chưa cung cấp phát hiện vị trí động vật, phân loại từng con trong ảnh nhiều đối tượng hoặc cơ chế từ chối loài ngoài tập lớp.
