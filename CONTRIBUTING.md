# Cách làm việc của nhóm

1. Đọc README và issue được giao; cài môi trường và chạy kiểm tra bộ khung.
2. Tạo nhánh riêng: `git switch -c ten-nhanh` (ví dụ `dai/preprocessing`, `phat/cnn-baseline`, `tin/ui`).
3. Làm phần trong issue, giữ đúng đầu vào/đầu ra ở docs/INTERFACES.md. Muốn đổi định dạng dùng chung phải báo hai người còn lại.
4. Kiểm tra thay đổi bằng `git diff`; thêm đúng file cần bàn giao thay vì thêm toàn bộ thư mục một cách máy móc.
5. Gửi phần thay đổi để Phát review. Chỉ đưa lên main khi Phát đã xem và đồng ý; không tự push thẳng main.
6. Khi bàn giao, bổ sung cách chạy, kết quả và minh chứng vào issue. File có sẵn trong bộ khung không có nghĩa đã hoàn thành task.

## File nên có trong repo

Mã nguồn đang dùng, cấu hình, script cần chạy lại, metadata nhãn/split, tài liệu hướng dẫn và nội dung báo cáo do nhóm chủ động bàn giao.

## File giữ ngoài Git

- Dataset ảnh/ZIP, .venv, cache, __pycache__, file tạm và thông tin đăng nhập.
- Model/checkpoint lớn: bàn giao qua nơi lưu riêng và ghi cách tải/phiên bản.
- Nhật ký máy, trạng thái trợ lý, hồ sơ nội bộ và kết quả kiểm tra tự sinh: lưu cục bộ; khi cần báo cáo thì trích phần liên quan có kiểm chứng.
- Pilot cũ không còn thuộc pipeline đang triển khai. Nếu dùng lại làm đối chứng phải ghi rõ dữ liệu và cấu hình.

## Đóng issue

Chỉ đóng khi đã có đầu ra theo checklist, chạy/kiểm tra lại được, có ghi chú cho báo cáo và người phụ trách giải thích được phần mình. Nếu bị chặn, ghi cụ thể cần ai bàn giao thứ gì; vẫn làm các mục độc lập còn lại.
