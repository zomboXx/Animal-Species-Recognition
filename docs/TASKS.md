# Checklist công việc

## Ngày 1

| ID | Đầu việc | Chủ trì hiện tại | Trạng thái | Minh chứng |
|---|---|---|---|---|
| PRE-01 | Lộ trình 7 ngày và phạm vi v0.1 | Codex cùng người dùng | Có từ lượt trước, không có thời lượng gốc | ../../output/animal_species_plan |
| D1-00 | Quy tắc tiếp nối và công cụ nhật ký | Codex | Hoàn thành khởi tạo | AGENTS.md, scripts/worklog.py |
| D1-01 | Công nghệ, kiến trúc, pipeline, khung báo cáo | Codex | Hoàn thành tài liệu thiết kế | docs/TECHNOLOGY_AND_ARCHITECTURE.md, docs/PIPELINES.md, docs/REPORT_OUTLINE.md |
| D1-02 | Tải và giải nén Animals-10 | Codex/máy | Hoàn thành | artifacts/evidence/dataset_download.json |
| D1-03 | Môi trường riêng, lock và phụ thuộc | Codex/máy | Hoàn thành | requirements.lock.txt, artifacts/evidence/environment.json |
| D1-04 | Audit, mapping, split và hình dataset | Codex/máy | Hoàn thành bước kiểm kê ban đầu | data/metadata/versions/v1, artifacts/evidence/dataset_audit_checks.json |
| D1-04R | Rà soát ứng viên và khóa manifest v2 | Codex | Hoàn thành | data/metadata/manual_review.json, data/metadata/dataset_summary.json |
| D1-05 | M0 pilot, khung app và kiểm tra tích hợp | Codex/máy | Hoàn thành phạm vi pilot/khung | artifacts/evidence/day01_m0_pilot_reviewed, artifacts/evidence/day01_integration_checks.json |
| D1-06 | Tổng hợp và bàn giao Ngày 1 | Codex | Hoàn thành hồ sơ, cập nhật báo cáo bằng sự kiện đóng phiên | docs/DAY_01_HANDOVER.md, reports/daily/day_01.md, reports/weekly/week_01.md |
| D1-DOCX-01 | Chuyển hồ sơ Ngày 1 thành báo cáo Word | Codex | Hoàn thành, 20 trang; kiểm tra mục lục, số liệu, liên kết và toàn bộ trang render | reports/word/AnimalLens_Bao_cao_Ngay_1.docx, artifacts/evidence/day01_word_report_verification.json |
| D1-CONSULT-01 | Làm rõ DIP, trích đặc trưng và transfer learning | Codex | Hoàn thành đối chiếu tài liệu và giải thích; chưa thay phương pháp triển khai | docs/DIP_AND_TRANSFER_LEARNING.md |
| D1-SCOPE-02 | Ghi nhận classification là chính, transfer learning do giảng viên gợi ý | Codex | Hoàn thành xác nhận và cập nhật định hướng; chưa triển khai CNN | docs/PROJECT_STATE.md, docs/DIP_AND_TRANSFER_LEARNING.md |
| D1-PROPOSAL-03 | Đề xuất v2 classification bằng MobileNetV2 và ba thí nghiệm | Codex | Hoàn thành tài liệu đề xuất và tra cứu preprocessing chính thức; chưa triển khai/benchmark CNN | docs/PROPOSAL_V2_TRANSFER_CLASSIFICATION.md, artifacts/evidence/transfer_learning_proposal_source.json |
| D1-REFINE-04 | Làm rõ độ sâu augmentation và phương án trích đặc trưng DIP | Codex | Hoàn thành tài liệu thảo luận CNN + LBP đa tỉ lệ; chưa chốt hoặc triển khai | docs/DIP_DEPTH_OPTION_CNN_LBP.md |
| D1-PLAN-05 | Đọc lại yêu cầu/phiếu điểm; phạm vi, giai đoạn song song, phân công 15 mã và báo cáo/vấn đáp | Codex | Hoàn thành tài liệu đề xuất Word 17 trang, đối chiếu rubric và rà toàn bộ bản render Word; chưa là công việc A/B/C đã làm | reports/word/AnimalLens_Ke_hoach_va_Phan_cong.docx, docs/EXECUTION_PLAN_V3.json, artifacts/evidence/assignment_rubric_checks.json, artifacts/evidence/execution_plan_verification.json |
| D1-TEAM-06 | Gắn tên thật và cập nhật phân công theo deadline | Codex | Đã gắn Đại=A, Phát=B, Tín=C; bỏ dự toán giờ cá nhân, giữ deadline và nghiệm thu; đã rà 17 trang bản xuất Microsoft Word | docs/EXECUTION_PLAN_V3.json, reports/planning/Phan_cong_15_tieu_chi.csv, reports/word/AnimalLens_Ke_hoach_va_Phan_cong.docx |
| D1-ISSUES-07 | Tạo đúng 3 GitHub issues và chỉ rõ phụ thuộc theo đầu ra giữa chừng | Codex | Hoàn thành tạo/xác minh 3 issue, chưa thực hiện thay task của thành viên | docs/GITHUB_TASKS_G1.md, artifacts/evidence/github_issues_created.json |

## Task đã giao cho đợt đầu — hạn cuối Ngày 2

Ghi chú D1-SCAFFOLD-09: Codex đã tạo/push khung lên main (code commit 60a35d0), app tối thiểu, hợp đồng module, config và ZIP; 12 kiểm tra đạt ở workspace lẫn clone mới. Chưa thực hiện thuật toán/huấn luyện hoặc nghiệm thu thay G1-A/B/C. Đã cập nhật đầu 3 issue để bỏ chờ bootstrap. Xem README, docs/INTERFACES.md, artifacts/evidence/scaffold_checks.json, scaffold_handoff.json và scaffold_issue_updates.json.

Ghi chú D1-CLARIFY-08: đã kiểm tra file cục bộ và làm rõ pilot HOG có sẵn khác với bộ khung CNN/hybrid chung chưa được bàn giao. Chưa tạo/push khung mới hoặc thực hiện thay ba task. Minh chứng: `app.py`, `src/animallens/`, `pyproject.toml`, `docs/PROJECT_STATE.md`.

| ID | Người phụ trách | Công việc | Trạng thái | Issue |
|---|---|---|---|---|
| G1-A | Trần Phước Đại | Preprocessing P0/P1 và LBP mẫu; bàn giao preprocessing sớm | Đã tạo issue mở; chưa có minh chứng thực hiện của Đại | [#1](https://github.com/zomboXx/Animal-Species-Recognition/issues/1) |
| G1-B | Nguyễn Đức Phát | Đưa bộ khung/metadata lên repo sớm; baseline CNN T1 | Đã tạo issue mở, assignee zomboXx; chưa có minh chứng thực hiện của Phát | [#2](https://github.com/zomboXx/Animal-Species-Recognition/issues/2) |
| G1-C | Lê Cao Việt Tín | Khung UI/schema/protocol ablation, nghiệm thu bằng fixture có nhãn | Đã triển khai code/tài liệu (`app.py`, `docs/ABLATION_PLAN.md`, `scripts/check_g1_c.py`, `reports/member_notes/G1-C_LeCaoVietTin.md`); 12/12 `check_scaffold` + 14/14 `check_g1_c` đạt qua `AppTest`; chờ ảnh chụp trình duyệt + PR review của Phát trước khi đóng issue | [#3](https://github.com/zomboXx/Animal-Species-Recognition/issues/3) |

Phụ thuộc: Phát bàn giao skeleton/metadata/schema đầu #2 -> Đại/Tín làm việc chung repo; Đại giao prepare_view giữa #1 -> Phát chạy baseline chính thức. Phát cài môi trường/trainer và Tín dựng UI song song; không đợi toàn issue khác đóng. Tích hợp model thật/ablation thật thuộc đợt sau. Xem `docs/GITHUB_TASKS_G1.md`.

## Chưa thuộc thành quả đã hoàn thành

- T0-T3 theo phương án v3 trên dữ liệu chính, lựa chọn cấu hình bằng validation; CNN/hybrid chưa triển khai.
- Đánh giá test cuối, robustness/ablation chính thức, phân tích lỗi đầy đủ.
- Sản phẩm hai màn hình hoàn chỉnh, kiểm tra trình duyệt/máy khác, báo cáo Word >=40 trang.
- Tự nhận bàn giao/rà/tái chạy tài nguyên đã có, xác nhận phân vai và năng lực vấn đáp của từng thành viên; mọi phân công CSV vẫn là dự kiến.

## Thông tin chờ người dùng

Đã có tên: Trần Phước Đại (A), Nguyễn Đức Phát (B), Lê Cao Việt Tín (C). Chờ MSSV, ngày bảo vệ chính xác và mẫu báo cáo trường nếu có. Không hỏi quỹ giờ hoặc chặn việc vì chưa có máy riêng; giao việc theo deadline/điều kiện nghiệm thu, ghi thời gian thực khi phát sinh.

## Ưu tiên đầu Ngày 2

Dùng kế hoạch v3 với tên thật để nhận việc: G0 hợp đồng module rồi G1 song song preprocessing/LBP của Đại, CNN của Phát và app/báo cáo của Tín. Phạm vi đề xuất chỉ T0-T3 (một MobileNetV2, hai resize, hai bán kính LBP), không cộng fine-tuning của v2. Giữ manifest v2 và pilot HOG để tham chiếu; Accuracy pilot HOG 20,5% trên 1.000/200 không so trực tiếp với CNN full-data. Mỗi mã chỉ gắn tên chính thức sau nghiệm thu đầu ra và hỏi chéo, chưa ai được ghi nhận hoàn thành từ bảng phân công.
