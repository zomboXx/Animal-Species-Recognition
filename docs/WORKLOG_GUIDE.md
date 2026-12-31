# Ghi đầu việc, thời gian và minh chứng

Đây là yêu cầu làm việc của người dùng cho các lượt tiếp theo. Nhật ký trên đĩa và PROJECT_STATE là nguồn tiếp nối; không chỉ dựa vào trí nhớ hội thoại.

## Mỗi đầu việc cần ghi gì?

- ID không trùng, ngày dự án, người thực hiện, mô tả kết quả mong đợi.
- Trạng thái thực tế: đang làm, hoàn thành, bị chặn hoặc chưa làm.
- Thời điểm bắt đầu/kết thúc thực sự quan sát được, múi giờ Asia/Ho_Chi_Minh.
- Minh chứng tồn tại: tài liệu, code, log, manifest, metrics, hình hoặc kiểm tra.
- Hạn chế và phần còn thiếu. Có file khung không có nghĩa là đã hoàn thành chức năng/thí nghiệm cuối.

## Quy tắc thời gian

`logs/worklog.jsonl` là nhật ký nối thêm, không chỉnh giờ cho đẹp. Các cửa sổ task có thể chồng nhau khi máy chạy và Codex viết tài liệu; bộ tổng hợp gộp khoảng trùng khi tính thời gian đã quan sát. Thời gian tải/train trong artifact riêng là thời gian máy của tác vụ đó; không lấy cửa sổ task thay cho nó.

Thời lượng công việc trong các lượt trước chưa được đo được ghi là chưa ghi nhận. Công việc do A/B/C tự làm ngoài phiên chỉ được bổ sung khi người đó cung cấp thời gian/kết quả; phải ghi rõ tự báo, không suy ra từ hoạt động của Codex. Số giờ trong lộ trình là dự trù, không phải giờ đã làm.

## Lệnh thường dùng

```powershell
python -X utf8 scripts/worklog.py start D2-A-01 --day 2 --owner A --summary 'Công việc bắt đầu'
python -X utf8 scripts/worklog.py finish D2-A-01 --day 2 --owner A --summary 'Kết quả và điều đã kiểm chứng' --evidence artifacts/evidence/ten_file.json
python -X utf8 scripts/worklog.py note D2-A-02 --day 2 --owner A --status blocked --summary 'Lý do đang bị chặn'
python -X utf8 scripts/worklog.py report --day 2
python -X utf8 scripts/worklog.py report --week 1
```

`--evidence` nhận một hoặc nhiều đường dẫn tính từ gốc dự án và kiểm tra file/thư mục có tồn tại. Các lần làm tiếp một task đã đóng dùng ID phiên mới để giữ thời gian đúng.

## Báo cáo ngày và tuần

- Báo cáo ngày tự tổng hợp các sự kiện thuộc project_day, có kết quả, thời gian và minh chứng.
- Báo cáo tuần gom cùng các sự kiện gốc của tối đa 7 project_day, không cộng tổng báo cáo ngày vào lần nữa.
- Báo cáo tuần trong khi mới có Ngày 1 là bản lũy kế, không phải đã làm trọn tuần.
- Cập nhật PROJECT_STATE/TASKS sau mỗi phiên để người tiếp tục biết điều đã làm, chưa làm và quyết định đang dùng.
- Không tự tạo automation gửi báo cáo định kỳ vì người dùng mới yêu cầu lưu theo công việc, chưa yêu cầu lịch gửi.
