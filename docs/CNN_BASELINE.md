# Baseline T1: MobileNetV2 đóng băng

T1 đã có trainer, bundle tự chứa backbone/head và API dự đoán ảnh thật. Run `T1-pilot` sử dụng **1.000 ảnh train và 200 ảnh validation**, lấy tương ứng 100 và 20 ảnh mỗi lớp từ manifest v2, seed 42. Đây là pilot cân bằng lớp; chưa đánh giá toàn bộ validation hoặc test.

## Phương pháp

`prepare_view(P1)` được nhận nguyên trạng từ PR #4, commit `c56d699a0dd514be502a3b3e6160ec880d321e2d`. Hàm chỉnh EXIF, ghép alpha trên nền trắng, nội suy bilinear để cạnh ngắn bằng 232, làm tròn kích thước và crop giữa 224×224 theo cách Đại triển khai. CNN chỉ chuyển tensor về [0,1] và normalize với mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`; không resize/crop thêm.

MobileNetV2 dùng weights `IMAGENET1K_V2`, bỏ classifier ImageNet, pooling trung bình để nhận vector 1280 chiều. Backbone luôn `eval`, `requires_grad=False`, chạy trong `no_grad`; BatchNorm không cập nhật thống kê. Đặc trưng của hai tập được tính một lần, giữ trong RAM cùng nhãn/ID. Chỉ lớp `Linear(1280,10)` được học với CrossEntropyLoss trên logits và Adam. Softmax dùng khi xuất score, không đưa softmax vào trước CrossEntropyLoss.

Run pilot: 10 epoch, batch 32, LR 0,001, seed 42. Checkpoint được chọn theo **validation cross-entropy nhỏ nhất**, tại epoch 10. Validation phục vụ chọn checkpoint; test dành cho đánh giá sau khi khóa lựa chọn. Trainer hiện chỉ hỗ trợ T1; T0/T2/T3 báo chưa hỗ trợ, không âm thầm chạy thành T1.

## Kết quả đo

| Chỉ số | Validation pilot, 200 ảnh |
|---|---:|
| Accuracy | 0,9600 (192/200) |
| Macro Precision | 0,961284 |
| Macro Recall | 0,960000 |
| Macro F1 | 0,960069 |

Máy đo: GTX 1650 4 GB, Python 3.12.10, torch 2.6.0+cu124, torchvision 0.21.0+cu124. Thời gian chạy trainer khoảng 24,16 giây, không gồm cài thư viện/tải pretrained weights. Chi tiết ở `artifacts/runs/T1-pilot/timing.json` và `environment.json`. Đây là runtime máy; không phải giờ công thành viên.

Kết quả này không phải kết quả test, không đại diện chắc chắn cho toàn bộ dữ liệu và không so sánh trực tiếp với pilot HOG cũ dùng tập con khác. Chưa có kết quả fusion LBP, ablation hay kiểm chứng loài ngoài 10 lớp.

## Cài và chạy lại

Cài phụ thuộc cơ bản theo README, rồi chọn cặp DL phù hợp thiết bị. Cặp sau đã được kiểm trên máy Windows hiện tại; máy CPU hoặc GPU khác cần chọn bản theo hướng dẫn PyTorch.

```powershell
# Đã chạy bằng uv trong môi trường hiện tại (môi trường này không có pip):
uv --cache-dir .cache/uv pip install --python .venv/Scripts/python.exe -r requirements-dl-cu124.txt

# Tải ImageNet weights một cách tường minh, chỉ cần làm một lần:
.\.venv\Scripts\python.exe scripts/train_cnn.py --prepare-weights --device cuda

# Clone mới: tạo run T1-pilot; trainer từ chối ghi đè run đã có.
# Nếu đã có run này, chọn tên mới và đổi đường dẫn ở các lệnh phía dưới.
.\.venv\Scripts\python.exe scripts/train_cnn.py --run T1 --device cuda --batch-size 32 --train-per-class 100 --validation-per-class 20 --output artifacts/runs/T1-pilot

# Kiểm run đã bàn giao:
.\.venv\Scripts\python.exe scripts/check_cnn.py --run-dir artifacts/runs/T1-pilot
.\.venv\Scripts\python.exe scripts/check_scaffold.py

# Dự đoán một ảnh validation đã chọn, không cần tải weights lần nữa:
$image = (Import-Csv artifacts/runs/T1-pilot/validation_selection.csv | Select-Object -First 1).path
.\.venv\Scripts\python.exe scripts/predict_cnn.py --bundle artifacts/runs/T1-pilot/bundle.pt --image $image
```

Có thể dùng `--device cpu` nếu không có CUDA. Seed và danh sách ảnh được lưu để tái chạy; không cam kết kết quả giống từng bit giữa các thiết bị/phiên bản thư viện.

## Bundle và kết nối giao diện

```python
from PIL import Image
from animallens.inference import load_predictor

predictor = load_predictor('artifacts/runs/T1-pilot/bundle.pt')
with Image.open('path/to/image.jpg') as image:
    result = predictor.predict(image)
print(result.label, result.top_k, result.elapsed_ms)
```

API `load_predictor(bundle_path)` và `Predictor.predict(PIL.Image) -> Prediction` giữ nguyên; thêm tùy chọn `device='cpu'`. Kết quả có `status='ok'`, `score_type='softmax'`, `model_role='T1-pilot'`, 10 score xếp giảm dần, thời gian tính cả preprocessing và các ảnh `original_rgb`, `view_rgb` thực sự dùng. Softmax không phải độ chính xác của một ảnh.

Gọi backend bằng **ảnh gốc còn EXIF/alpha**. UI có thể tạo bản RGB riêng để xem trước; không chuyển ảnh gốc sang RGB rồi truyền bản xem trước cho backend. Bước đó sẽ mất alpha hoặc EXIF trước pipeline chung. UI hiện tại/PR #5 còn cần sửa chỗ này khi tích hợp. Trong bản local hiện tại, `app.py` vẫn là scaffold, mặc định chưa nối model; có thể dùng CLI/API ngay. Chưa merge PR giao diện hoặc PR dữ liệu.

`bundle.pt` chứa state dict backbone, head và metadata; `torch.load(..., weights_only=True)` chỉ nạp bundle cục bộ. Không tự tải ImageNet weights khi nạp bundle hoặc mở UI. Lỗi đường dẫn/bundle/metadata/normalization được báo rõ, không chuyển sang dự đoán giả. Bundle kiểm fingerprint preprocessing để tránh lệch pipeline; `.gitattributes` giữ LF cho Python giữa Windows/Linux. Nếu thay preprocessing thật sự, cần review và tạo bundle tương ứng.

Pretrained weights lấy từ `https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth`, cache trong `.cache/torch/checkpoints/`. Bundle đã học nằm cục bộ tại `artifacts/runs/T1-pilot/bundle.pt`; chưa có URL tải công khai cho bundle này. File lớn được ignore khỏi Git. Gói bàn giao cục bộ chứa bundle, metadata và hướng dẫn được tạo ở `release/AnimalLens_G1B_T1_pilot.zip`.

## Minh chứng và kiểm tra

Bản minh chứng để review trên GitHub nằm ở [reports/experiments/T1-pilot](../reports/experiments/T1-pilot/README.md), gồm cấu hình, danh sách mẫu, dự đoán, lịch sử học, biểu đồ, checksum bundle và kết quả tự kiểm. Đây là snapshot của run đo trên máy đã nêu; không chứa ảnh dataset hoặc bundle trọng số. Clone mới cần chạy lệnh train phía trên để tạo bundle cục bộ trước khi dùng predict/check_cnn. Tái chạy trên thiết bị khác có thể cho score/checksum khác.

Run lưu `config.json`, `environment.json`, `train_selection.csv`, `validation_selection.csv`, `history.csv`, `learning_curves.png`, `bundle.pt`, `bundle_metadata.json`, `predictions.csv`, `confusion_matrix.csv`, `result.json`, `timing.json`, `provenance.json`. ID là `path`; checksum ảnh được đối chiếu trước khi giải mã. Metadata kiểm số lớp, split/count, mapping và nhóm trùng giữa split. Không mở ảnh test trong trainer.

`scripts/check_cnn.py` kiểm frozen/eval/no_grad/BatchNorm, normalization, EXIF/alpha, dự đoán cả 10 lớp mẫu, nạp lại bundle không tải mạng, lỗi bundle/đường dẫn/metadata, tính lại metric từ CSV, chọn checkpoint, danh sách ảnh xác định và khả năng đọc `RunResult` cho UI. Các ảnh tổng hợp chỉ phục vụ kiểm hợp đồng. Không coi kiểm tự động là rà chéo/vấn đáp của thành viên.

Nguồn tham khảo: [Torchvision MobileNetV2](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.mobilenet_v2.html), [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), [transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html). Nhóm tái sử dụng bộ lọc pretrained, chỉ học head; chưa thiết kế/học lại backbone.
