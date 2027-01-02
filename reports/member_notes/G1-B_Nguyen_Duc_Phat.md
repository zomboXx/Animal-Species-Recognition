# G1-B · Baseline MobileNetV2 và bộ dự đoán

Người phụ trách issue: Nguyễn Đức Phát · [Issue #2](https://github.com/zomboXx/Animal-Species-Recognition/issues/2).

Phần kỹ thuật trong phiên này do **Codex chuẩn bị theo yêu cầu của Phát**. Phát chưa tự xác nhận đọc/hiểu/tái chạy hoặc qua rà chéo. Không tính phiên trợ lý là giờ công của Phát.

- Cửa sổ Codex bắt đầu được ghi nhận: 02/01/2027 03:09:17 (+07); mốc kết thúc chính xác nằm trong `logs/worklog.jsonl`, task `G1-B-IMPLEMENT-01`.
- Trainer chạy 03:14:51–03:15:15 (+07), runtime máy 24.157 giây; trích feature train 18.977s, validation 3.218s, học head 0.739s. Không gồm cài torch/tải weights.
- Nhận từ bộ khung: manifest v2, mapping, contracts, cấu hình T0–T3. Nhận `prepare_view` nguyên trạng từ PR #4, commit `c56d699a0dd514be502a3b3e6160ec880d321e2d`. Chưa merge PR.
- Chuẩn bị trong phiên: môi trường torch/CUDA, extractor 1280 chiều frozen, trainer T1, bundle tự chứa, loader và predict CLI, kiểm tự động, tài liệu CNN và ghi chú tích hợp.
- Pilot: 100 ảnh train/lớp, 20 validation/lớp; tổng 1.000/200. Giữ split gốc, chọn mẫu theo SHA-256(seed:path). Batch 32, Adam LR 0,001, 10 epoch, seed 42, chọn epoch 10 theo validation CE nhỏ nhất. Test không dùng.
- Kết quả: Accuracy 0,9600; macro P 0.961284, R 0.960000, F1 0.960069. Chỉ là pilot validation cân bằng lớp.
- Kiểm: 33/33 backend và 12/12 scaffold regression qua; predict CLI thực chạy và xuất JSON UTF-8 khi redirect. Đã sửa lỗi encoding Windows phát hiện trong kiểm thực tế.
- Bundle: `artifacts/runs/T1-pilot/bundle.pt`, gói bàn giao `release/AnimalLens_G1B_T1_pilot.zip`. Chưa có URL tải công khai. Weights/bundle/dataset không nằm trong Git.
- Chi tiết phương pháp, lệnh train/predict, giải thích frozen/logits/loss/normalization/validation-test và nguồn tham khảo: [CNN_BASELINE.md](../../docs/CNN_BASELINE.md).
- Hình loss/accuracy: `artifacts/runs/T1-pilot/learning_curves.png`. Dự đoán từng ảnh và confusion matrix nằm cùng run, có manifest/config/source hashes.
- Lưu ý cho Tín: truyền PIL gốc còn EXIF/alpha vào backend; dùng bản RGB riêng cho xem trước. PR #5 hiện chuyển RGB trước backend nên cần sửa khi tích hợp. Đường dẫn loader là file bundle.pt, không phải thư mục.
- Phần chưa xác nhận: UI model thật trong trình duyệt, full-data training/test, T0/T2/T3, hỏi chéo và nghiệm thu cá nhân. Không đóng issue hoặc nhận điểm tiêu chí từ kết quả trợ lý.
- Trạng thái Git: nhánh local `feature/g1-b-cnn-baseline`; chưa commit/push; giữ nguyên các thay đổi dọn repo đã staged từ phiên trước.
- Sau báo cáo cục bộ, Phát yêu cầu tạo PR và đưa báo cáo lên issue. Bản đưa review nằm ở nhánh `review/g1-b-cnn-baseline`, chưa merge/đóng issue; code do Codex chuẩn bị chưa được nhận là nghiệm thu cá nhân. Minh chứng có thể xem trên GitHub ở [reports/experiments/T1-pilot](../experiments/T1-pilot/README.md).
- Cửa sổ ghi nhận ban đầu 03:09:17–13:49:20 (+07) chứa khoảng không quan sát 03:18:40–13:48:43; không coi đó là giờ làm liên tục. Thời gian thành viên tự làm chưa được cung cấp.
