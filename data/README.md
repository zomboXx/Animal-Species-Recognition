# Dữ liệu AnimalLens

Nguồn Animals-10: https://www.kaggle.com/datasets/alessiocorrado99/animals10 . Không kèm ảnh/ZIP trong Git hoặc gói khung.

1. Chạy scripts/download_dataset.py bằng .venv, hoặc nhận ảnh từ máy Phát.
2. Giữ cấu trúc data/raw/raw-img/<tên lớp tiếng Ý>/<tên ảnh> đúng cột path của metadata/manifest.csv.
3. Giữ manifest v2 và class_mapping.json; không chia lại. Kiểm ảnh trùng/nhãn được ghi ở manual_review.json.
4. 26.178 ảnh dùng được, train 18.307 / validation 3.941 / test 3.930. Một bản sao ảnh ngựa bị gán nhãn bò đã loại theo review.
5. Không chạy audit_dataset.py hoặc apply_dataset_review.py để ghi đè dữ liệu đã khóa nếu chưa có quyết định thay phiên bản. Có thể đọc mã/các bảng để tự rà và viết báo cáo.

scripts/check_scaffold.py kiểm metadata không cần ảnh. Việc mở UI/fixture không chứng minh đã có dataset trên máy; train thật cần ảnh đầy đủ.
