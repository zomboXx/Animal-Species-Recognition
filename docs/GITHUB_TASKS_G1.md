# Ba task đợt triển khai đầu tiên

Repo: https://github.com/zomboXx/Animal-Species-Recognition

**Cập nhật bàn giao:** bộ khung Codex đã có trên main, code commit `60a35d0`; đọc README và INTERFACES.md. Ba issue đã được cập nhật đầu nội dung. Không còn chờ Phát cung cấp skeleton/metadata; các mô tả repo trống dưới đây giữ bối cảnh khi mới giao task. Phát tiếp tục CNN, Đại làm preprocessing/LBP, Tín làm UI. Khung chưa phải thuật toán/model hoàn chỉnh hoặc đóng góp cá nhân đã nghiệm thu.

Đã tạo đúng 3 issue theo yêu cầu người dùng. Hạn chung là cuối Ngày 2 của dự án, chưa quy thành ngày lịch. Đây là ba gói công việc đầu tiên của lộ trình bảy ngày, không phải ba gói ôm toàn bộ đồ án. Mỗi issue có checklist thực hiện/nghiệm thu, phần báo cáo, câu hỏi vấn đáp và yêu cầu thời gian thực/minh chứng. Cả ba còn mở; việc tạo issue không chứng minh thành viên đã làm xong task.

| ID | Người phụ trách | Task | Issue | GitHub assignee |
|---|---|---|---|---|
| G1-A | Trần Phước Đại | Preprocessing dùng chung P0/P1, LBP trên ảnh mẫu và minh chứng | [#1](https://github.com/zomboXx/Animal-Species-Recognition/issues/1) | Chưa có username; đã ghi tên trong tiêu đề và nội dung |
| G1-B | Nguyễn Đức Phát | Đưa bộ khung đã có lên repo, rồi chạy baseline MobileNetV2 frozen T1 | [#2](https://github.com/zomboXx/Animal-Species-Recognition/issues/2) | zomboXx |
| G1-C | Lê Cao Việt Tín | Khung Streamlit, adapter/schema kết quả và protocol ablation | [#3](https://github.com/zomboXx/Animal-Species-Recognition/issues/3) | Chưa có username; đã ghi tên trong tiêu đề và nội dung |

## Phụ thuộc là mốc bàn giao, không phải đóng toàn issue

```mermaid
flowchart LR
  B0["Phát: bộ khung, metadata và schema sớm"] --> A0["Đại: prepare_view P0/P1"]
  B0 --> B1["Phát: môi trường và trainer"]
  B0 --> C0["Tín: UI với fixture có nhãn kiểm thử"]
  A0 --> B2["Phát: baseline T1 bằng pipeline chung"]
  B1 --> B2
  A0 --> A1["Đại: tiếp tục LBP và minh họa"]
```

1. Repo được quan sát đang trống, nên Phát bàn giao sớm bộ khung/metadata đã có trong task #2 để hai bạn clone/làm PR; không đợi train xong. Trước bàn giao, Đại vẫn đọc tài liệu/tính LBP mẫu, Tín phác luồng/schema.
2. Phát chuẩn bị môi trường/weights/trainer đồng thời với preprocessing của Đại. Phát cần nhận `prepare_view` của #1 để nghiệm thu baseline theo pipeline chung; không chờ toàn bộ LBP hay #1 đóng.
3. Tín dùng hợp đồng Prediction để dựng/kiểm UI. Task #3 được nghiệm thu bằng fixture ghi nhãn rõ; không chờ model thật. Tích hợp bundle T1 và ảnh trung gian thật thuộc đợt Ngày 3, ablation thật thuộc Ngày 3-4.

Không đặt quan hệ blocking giữa toàn bộ #1 và #2 vì sẽ tạo cảm giác phụ thuộc vòng; các phụ thuộc là các đầu ra giữa chừng như trên. Chỉ đóng issue sau khi có minh chứng, phần báo cáo và tự giải thích được.

## Tài nguyên và điều kiện bàn giao

- Bộ dữ liệu đã có tại máy Phát, manifest v2 giữ 26.178 ảnh, train 18.307 / validation 3.941 / test 3.930. Không chia lại. `path` làm image_id ổn định vì manifest hiện chưa có cột image_id riêng.
- Phát đưa phần code/metadata cần thiết lên repo sau khi rà danh sách file; ảnh thô/ZIP, môi trường và checkpoint lớn không đưa vào Git. Phiên tạo issue này chưa push code hoặc khởi tạo checkout.
- `prepare_view`: EXIF/RGB/alpha; P0 kéo giãn 224; P1 cạnh ngắn 232/crop 224; trả ảnh RGB cùng ảnh trung gian. CNN và LBP dùng cùng view; normalization CNN thực hiện sau đó đúng một lần.
- Prediction: label, top_k, score_type, elapsed_ms, stages, model_role. RunResult có run/split/n_samples/config/metrics/time. Chưa có kết quả thật phải thể hiện rõ; fixture không phải kết quả thực nghiệm.
- Mỗi người viết phần mình ngay khi làm, lưu commit/config/lệnh chạy/hình và thời gian thực. Không có dự toán quỹ giờ cá nhân.

Minh chứng: `artifacts/evidence/github_issues_created.json`, bản đọc lại công khai từ GitHub REST ở `artifacts/evidence/github_issues_api_readback.json`; bản nội dung issue ở `reports/planning/github_issues/issue_01.md` đến `issue_03.md`.
