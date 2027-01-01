# Trạng thái dự án AnimalLens

## Yêu cầu hiện hành

Hoàn thiện Ngày 1: chốt công nghệ/hướng xây dựng, pipeline và khung báo cáo; thực hiện phần dữ liệu/pilot khả thi theo kế hoạch nếu có thể. Từ lượt này trở đi phải lưu từng đầu việc, thời gian và minh chứng để tổng hợp ngày/tuần.

Nhóm đã có tên: **A = Trần Phước Đại, B = Nguyễn Đức Phát (người dùng), C = Lê Cao Việt Tín**. Phát có kiến thức CNN cơ bản; Đại và Tín có năng lực tương đương theo người dùng, chưa có thế mạnh riêng được xác nhận. Bảo vệ khoảng 10-12/1, chưa rõ ngày chính xác; năm sắp tới là giả định lịch. Người dùng yêu cầu giao task theo deadline, không cần xét quỹ giờ; không hỏi lại giờ rảnh hoặc dự toán giờ công cá nhân. Vẫn ghi thời gian thực và minh chứng. Chưa có MSSV/mẫu Word trường; repo GitHub đã được cung cấp ở lượt tạo issues, thư mục cục bộ chưa là Git checkout.

## Định hướng mới nhất, ưu tiên hơn đề xuất cũ

Người dùng đã yêu cầu chuẩn bị bộ khung. Đã tạo khung CNN-era trong chính `DIP/AnimalLens`: app tối thiểu (mặc định unavailable), contracts/adapter/fixture tách rõ, cấu hình T0-T3 và CLI xem cấu hình. `preprocessing.py`/`texture.py` là TODO của Đại; `cnn.py`/load_predictor là TODO của Phát; Tín hoàn thiện app. Các thuật toán chưa triển khai báo lỗi rõ, không tạo checkpoint giả. PyTorch là dependency tùy chọn, chưa cài/benchmark. App HOG cũ được giữ ở `legacy/app_hog_pilot.py`. README mới là hướng dẫn bắt đầu của nhóm; `docs/INTERFACES.md` quy định bàn giao. Đây là tài nguyên Codex, chưa được nhận là công việc đã nghiệm thu của ba thành viên.

Đã khởi tạo Git tại project root, gắn origin và **push khung lên main**, commit code `60a35d09c5dcab22f41645e6adf6e446005d446c`; các đoạn "chưa có Git checkout/repo trống" bên dưới là lịch sử. Đã qua 12 kiểm tra cả tại workspace và bản clone mới từ GitHub; bản clone dùng thư viện trong .venv sẵn có nhưng import code từ clone/src. Chưa kiểm cài dependency trên máy sạch, CUDA, trực quan trình duyệt hoặc CNN thật. Minh chứng `artifacts/evidence/scaffold_checks.json` và `scaffold_handoff.json`. Gói ZIP ở `release/AnimalLens_starter.zip`, không có ảnh/ZIP dataset/môi trường/weights/tài liệu nguồn PDF/XLSX. Các tài liệu lịch sử cục bộ được nhắc ở dưới có thể không kèm bộ khung chia sẻ.

Đã cập nhật đầu cả 3 issue bằng ghi chú "Bộ khung đã sẵn sàng" và đọc lại xác nhận; không tạo thêm issue hoặc đóng task sinh viên. Đại và Tín không còn chờ bước cung cấp bộ khung của Phát; Phát vẫn chờ prepare_view của Đại để chạy baseline chính thức. Ghi rõ tài nguyên do Codex bàn giao, chưa phải đóng góp được nghiệm thu của sinh viên. Minh chứng `artifacts/evidence/scaffold_issue_updates.json`.

Làm rõ sau khi người dùng hỏi "mình có khung gì đâu": các file `app.py`, `src/animallens/`, `pyproject.toml` có thật trên máy và là pilot HOG/LinearSVC do Codex chuẩn bị trước; chúng chưa là bộ khung CNN/hybrid được bàn giao để nhóm bắt đầu. Không nói như thể người dùng đã nhận một bộ khung chung hoặc đã có mã trên GitHub. Cần phân biệt khung báo cáo, pilot cục bộ và bộ khung triển khai mới. Lượt làm rõ này chỉ kiểm tra file và giải thích, chưa tạo/push bộ khung mới, chưa sửa issue.

Đã có repo người dùng cung cấp: https://github.com/zomboXx/Animal-Species-Recognition. Theo yêu cầu mới đã tạo **đúng 3 issue đợt đầu, hạn cuối Ngày 2**: #1/G1-A Đại preprocessing + LBP mẫu; #2/G1-B Phát bàn giao bộ khung/metadata sớm rồi baseline CNN frozen; #3/G1-C Tín khung Streamlit/schema/protocol ablation. Xem `docs/GITHUB_TASKS_G1.md`. Issue #2 gắn assignee `zomboXx`; #1/#3 có tên đầy đủ trong tiêu đề/body, chưa gắn tài khoản vì chưa có username Đại/Tín. Tất cả còn mở, chưa có đóng góp cá nhân được nghiệm thu.

Repo được quan sát đang trống; thư mục AnimalLens cục bộ không phải Git checkout, chưa có lệnh gh và phiên này chưa push code. Phát cần bàn giao tài nguyên khởi động ở đầu #2, sau đó ba người làm song song. Phát chỉ cần chờ preprocessing giữa chừng của Đại để nghiệm thu baseline chính thức, không chờ LBP hoàn tất. Tín nghiệm thu khung bằng fixture có nhãn, không chờ model; tích hợp thật/ablation thật ở đợt tiếp. Nội dung và trạng thái 3 issue đã được xác minh trực quan và đọc lại qua GitHub REST công khai; minh chứng `artifacts/evidence/github_issues_created.json`. Việc tạo issue không đồng nghĩa hoàn thành task.

Sau yêu cầu đọc lại PDF/phiếu điểm và tổ chức công việc theo giai đoạn, đã lập **phương án triển khai v3 để chốt** ở `reports/word/AnimalLens_Ke_hoach_va_Phan_cong.docx` (17 trang, đã render bằng Microsoft Word và rà từng trang). Dữ liệu kế hoạch ở `docs/EXECUTION_PLAN_V3.json`, bảng phân công dự kiến ở `reports/planning/Phan_cong_15_tieu_chi.csv`. Đây là tài liệu đề xuất hoàn chỉnh, **chưa được người dùng xác nhận lựa chọn, chưa là công việc A/B/C đã làm**. Khi đọc kế hoạch hiện hành, ưu tiên v3 thay vì cộng các thí nghiệm của mọi đề xuất trước.

V3 giới hạn classification 10 lớp trên manifest v2; đề xuất MobileNetV2 pretrained đóng băng + head tuyến tính, so sánh bốn cấu hình: T0 kéo giãn 224, T1 resize/crop theo weights, T2 T1 + uniform LBP R=1, T3 T1 + LBP R=1/R=2. T0/T1 trả lời tác động preprocessing, T1/T2 nhánh đặc trưng bổ sung, T2/T3 ablation đa tỉ lệ. Chưa triển khai CNN/hybrid hoặc hứa LBP sẽ cải thiện. Fine-tuning/augmentation nhiều nhánh của v2 không cộng vào phạm vi bắt buộc v3.

Phân công theo thông tin mới: Đại (A) dữ liệu/DIP/bộ đo/hình; Phát (B) mô hình/phân tích/so sánh/master Word; Tín (C) đặc tả/app/ablation/đủ mục và nguồn báo cáo. Phát được gán vai CNN theo nền tảng đã có; Đại/Tín được chia hai gói độc lập, không suy diễn chênh lệch năng lực giữa hai bạn. Tên trong kế hoạch chỉ trách nhiệm, chưa xác nhận đóng góp trên phiếu. Mỗi người phụ trách đúng 5 mã rubric; mỗi mã một chủ trì, 110 điểm thang/người trước trần, khả năng đạt trần 100 nếu kết quả thực đạt. Đối chiếu đủ 15 mã và trọng số tại `artifacts/evidence/assignment_rubric_checks.json`. Chỉ ghi tên chính thức khi có dấu vết thực hiện, giải thích được, tự tái chạy/truy nguồn được và qua hỏi chéo; chưa ai được coi đã đạt.

G0-G6 tương ứng Ngày 1-7; có hợp đồng module sớm, bàn giao preprocessing A -> B/C, CNN B và LBP A chạy song song, B ghép head sau cache, A kiểm metrics rồi B phân tích/C tổng hợp ablation. C dựng app từ schema và tích hợp T1 sớm. Cả ba viết ngay phần mình; A khoảng 14 trang, B 15, C 15 gồm refs; dự trù 42 trang nội dung chính + 2 trang refs. Đã bỏ dự toán giờ cá nhân A26/B26,5/C27 theo chỉ dẫn mới; không chuyển thành giờ công thực. Hạn mỗi giai đoạn là cuối ngày tương ứng; Đại có ví dụ LBP tính tay, Tín có ví dụ confusion matrix/ablation ở G0; Phát hướng dẫn CNN chung nhưng không làm thay. Máy riêng của thành viên chưa rõ, không chặn giao việc. Word và JSON/CSV đã cập nhật tên/chính sách deadline; bản cũ được lưu ở reports/planning/archive/before_member_assignment/ để giữ lịch sử. Nội dung kỹ thuật vẫn là đề xuất, không suy ra đã được chấp thuận từ việc cung cấp tên.

Đã đọc lại cả 3 trang PDF và 2 sheet XLSX từ Downloads; hash khớp bản lưu. Bằng chứng ở `artifacts/evidence/rubric_requirements_recheck.json`. Tài liệu yêu cầu so sánh mô hình lẫn preprocessing, báo cáo >=40 trang không tính phụ lục, CNN được chấp nhận; sheet Hướng dẫn quy định mỗi mã một sinh viên và video riêng theo nội dung. Công thức tổng/cột video mẫu có dấu hiệu lệch, đã ghi lưu ý trong Word; không sửa workbook gốc. Xác minh đầu ra Word tại `artifacts/evidence/execution_plan_verification.json`.

Các đoạn sau giữ lịch sử tư vấn/đầu ra cũ, không thay thế kế hoạch v3 ở trên.

Người dùng xác nhận rõ: **mục tiêu chính là classification và transfer learning là gợi ý của giảng viên**. Không chuyển trọng tâm thành bài toán khử nhiễu/khôi phục hoặc buộc dùng HOG/LBP để chứng minh đúng môn. HOG-SVM là pilot đã có, có thể giữ làm baseline. Phương án HOG+LBP/M2 trong tài liệu trước là đề xuất ban đầu, không phải yêu cầu bắt buộc của người dùng.

Hướng đang đề xuất là bộ phân loại CNN pretrained: trước hết học classifier với backbone đóng băng, sau đó có thể fine-tune một phần và so sánh. Chưa chốt backbone/framework mới và chưa triển khai hoặc huấn luyện DL. Cần thống nhất thiết kế tiếp theo dựa trên mục tiêu classification và thời gian nhóm.

Đã có đề xuất cụ thể v2 tại `docs/PROPOSAL_V2_TRANSFER_CLASSIFICATION.md`: MobileNetV2 weights IMAGENET1K_V2, PyTorch/torchvision; ba nhánh TN1 frozen, TN2 partial fine-tuning, TN3 cùng fine-tuning thêm gói augmentation. Cùng checkpoint warm-up và ngân sách so sánh để hạn chế nhiễu. Đây là phương án khuyến nghị để người dùng xem xét, chưa phải triển khai đã được thực hiện; chưa cài DL hoặc cập nhật Word theo phương án này.

Phản hồi tiếp theo: người dùng thấy augmentation mới ở mức nhập môn, chưa hài lòng chiều sâu DIP của v2. Đã nêu phương án trong `docs/DIP_DEPTH_OPTION_CNN_LBP.md`: CNN pretrained kết hợp nhánh LBP đa tỉ lệ do nhóm xây dựng, so sánh CNN/CNN+LBP đơn tỉ lệ/CNN+LBP đa tỉ lệ. Đây là phương án đang trao đổi, chưa được chốt hoặc triển khai; không cộng mọi thí nghiệm của cả hai phương án vào phạm vi bảy ngày.

Frozen backbone: vẫn tính đặc trưng trên từng ảnh, nhưng không học lại bộ lọc pretrained. Fine-tuning cập nhật các lớp được mở; mở block cuối không có nghĩa đã học lại các bộ lọc biên đầu mạng. Không nhận đóng góp thiết kế bộ trích đặc trưng khi thực tế chỉ tái sử dụng.

## Phương án thiết kế và mã đã có trước xác nhận này

Lượt tư vấn sau báo cáo Word làm rõ: DIP gồm cả biểu diễn/trích đặc trưng, không chỉ preprocessing; dùng transfer learning phù hợp mô tả đề tài và nhóm DL trong yêu cầu. Xem `docs/DIP_AND_TRANSFER_LEARNING.md`. Các gạch đầu dòng dưới mô tả thiết kế trước đó và phần đã triển khai, không thay thế định hướng mới nhất ở trên.

- 10 lớp Animals-10, một nhãn/ảnh, demo web cục bộ hai màn hình.
- Python 3.12, Pillow/OpenCV/scikit-image, scikit-learn LinearSVC, Streamlit, matplotlib/pandas.
- M0 HOG-SVM; M1 thêm LBP; M2 thêm một preprocessing được chọn bằng validation. MobileNet tùy chọn.
- Pipeline dùng chung train/evaluate/infer; test không chọn tham số; decision score không phải xác suất.
- Cấu hình khởi đầu và cách tổ chức đã ghi trong TECHNOLOGY_AND_ARCHITECTURE.md; sơ đồ trong PIPELINES.md.
- REPORT_OUTLINE.md là khung nội dung chi tiết, chưa phải báo cáo Word hoàn chỉnh 40 trang.

## Tình trạng cuối Ngày 1

- Môi trường `.venv` riêng và lock đã cài; kiểm tra phụ thuộc thành công. Thông số máy/phiên bản ở artifacts/evidence/environment.json.
- Animals-10 tải công khai và giải nén xong; artifacts/evidence/dataset_download.json ghi thời gian máy thực.
- Đã kiểm kê 26.179 ảnh, rà soát bốn ứng viên xung đột fingerprint và giữ 26.178 ảnh trong manifest v2. Một bản sao ảnh ngựa bị gán nhãn bò được loại; PNG bướm có alpha và ảnh nhện bị va chạm fingerprint được giữ. Xem data/metadata/manual_review.json.
- Split v2: train 18.307, validation 3.941, test 3.930. Không giao đường dẫn/checksum/nhóm fingerprint giữa split; không tuyên bố đã phát hiện mọi ảnh gần trùng.
- Bản inventory/manifest v1 trước review được giữ tại data/metadata/versions/v1. Khóa v2 cho các thí nghiệm tiếp theo; không tùy tiện chia lại.
- M0 pilot hiện hành: run `day01_m0_pilot_reviewed`, 1.000 train, 200 validation, 1.764 chiều, Accuracy 20,5%, macro F1 khoảng 0,205, baseline đoán một lớp trên mẫu cân bằng 10%. Chất lượng còn thấp; không gọi đây là kết quả test hoặc sản phẩm nhận dạng đủ tốt.
- Run v1 `day01_m0_pilot` là thử tính khả thi trước review. Không so sánh v1/v2 như ablation thuật toán: split và tập con đã thay đổi sau sửa dữ liệu. Không tuning theo test, chưa chạy test.
- Khung app Streamlit có hai tab, xem ảnh/HOG và kết quả pilot; M1/M2, LBP trên giao diện, robustness và so sánh cuối chưa hoàn thiện.
- Kiểm tra hợp đồng HOG/LBP, feature consistency, serialization/inference, split và tương tác ảnh mẫu qua AppTest đều qua. Chưa kiểm tra trình duyệt/máy thứ hai; không gọi AppTest là kiểm tra trực quan trình duyệt.
- REPORT_OUTLINE.md có tám phần chính, hướng dẫn tiểu mục/hình/bảng/minh chứng/người tổng hợp; chưa phải báo cáo Word >=40 trang.
- Các tài liệu kế hoạch từ lượt trước ở ../../output/animal_species_plan được lưu làm minh chứng tiền kỳ, không có thời lượng gốc.

## Thời gian và minh chứng

Đã có bản Word tổng hợp theo yêu cầu tiếp theo của người dùng: `reports/word/AnimalLens_Bao_cao_Ngay_1.docx`, 20 trang, mục lục tự động đã cập nhật, bốn sơ đồ pipeline và bốn hình dữ liệu/pilot được nhúng. Đã xuất bằng Microsoft Word và rà toàn bộ 20 trang; kết quả kiểm tra ở `artifacts/evidence/day01_word_report_verification.json`. Đây là báo cáo thiết kế/tiến độ có khung báo cáo cuối kỳ, không phải báo cáo học thuật hoàn chỉnh >=40 trang. Nhật ký trong Word là snapshot các phiên phát triển đến bàn giao 10:05; phiên đóng gói Word được ghi thêm trong worklog gốc.

Nhật ký ở logs/worklog.jsonl; báo cáo Ngày 1 và lũy kế Tuần 1 ở reports/daily/day_01.md và reports/weekly/week_01.md. Một khoảng wall time dài chưa có quan sát được ghi tại artifacts/evidence/timing_observation.json; không suy ra giờ làm tập trung hoặc giờ công A/B/C từ tổng cửa sổ. Tài liệu tiền kỳ không được gán thời lượng hồi cứu.

## Tình trạng Ngày 2 — cập nhật G1-C

- **G1-C (Lê Cao Việt Tín / issue #3):** Đã hoàn thiện bước triển khai UI Streamlit (`app.py`), tài liệu thiết kế giao thức ablation (`docs/ABLATION_PLAN.md`), script tự kiểm (`scripts/check_g1_c.py`) và ghi chú thành viên (`reports/member_notes/G1-C_LeCaoVietTin.md`).
  - `app.py` giữ tương thích bộ khung khởi tạo an toàn (`unavailable`), bổ sung mapping nhãn Anh–Việt (`data/metadata/class_mapping.json`), hiển thị `elapsed_ms`/`model_role`, hiển thị đúng `stages` do backend trả về, kết nối sẵn `load_predictor(bundle_path)` có bắt lỗi `NotImplementedError`/thiếu file/bundle lỗi, bắt lỗi file 0 byte / ảnh hỏng / `Prediction` sai hợp đồng, hiển thị đầy đủ các chỉ số `RunResult` `[0, 1]` và bảng cấu hình dự kiến `T0`–`T3`.
  - Đã tạo `.venv` cục bộ (Python 3.13 trên máy này; liên kết package qua `.venv/Lib/site-packages/animallens.pth` do máy dùng Python 3.13 và chưa cài `setuptools`, không sửa `pyproject.toml`). Đã chạy qua 12/12 kiểm tra `scripts/check_scaffold.py` (`artifacts/evidence/scaffold_checks.json`) và 14/14 kiểm tra `scripts/check_g1_c.py` (`artifacts/evidence/g1_c_ui_checks.json`) qua `AppTest` và dữ liệu mô phỏng.
  - **Hạn chế / chưa hoàn tất để đóng issue #3:** Chưa chụp ảnh/video trình duyệt trực tiếp; chưa kết nối model CNN thật của Phát (`#2`) hay `prepare_view`/`lbp_features` thật của Đại (`#1`); chưa có nhánh/PR riêng được Phát review (tạo nhánh bị chặn quyền `.git` trong sandbox); cần Tín tự rà lại code, chụp minh chứng trình duyệt và xác nhận khả năng tự giải thích trước khi đóng `#3`.

## Ưu tiên Ngày 2, chưa thực hiện

1. Đã có tên và phân vai Đại/Phát/Tín; bổ sung MSSV/mốc bảo vệ chính xác khi có, không hỏi lại quỹ giờ. Mỗi người nhận task và tự nghiệm thu phần mình (hiện G1-A của Đại và G1-B của Phát chưa có đóng góp mới trong repo này; G1-C cần thêm ảnh chụp trình duyệt + PR review).
2. Dùng phương án v3 làm bản chốt phạm vi: xác nhận phân vai theo người thật/tài nguyên; thực hiện G0 rồi G1 với preprocessing dùng chung, MobileNetV2 frozen và nhánh LBP song song. Nếu cần đổi phạm vi thì ghi quyết định; không cộng thêm toàn bộ thí nghiệm fine-tuning của v2.
3. Giữ manifest v2 và pilot HOG làm bằng chứng/baseline; chọn tham số và checkpoint bằng validation. Chất lượng/tài nguyên phải dựa trên kết quả thật, không cam kết trước chỉ số cao.
4. Tiếp tục ảnh trước/sau và nội dung báo cáo. Lấy mẫu trường trước khi khóa hình thức Word.
5. So sánh preprocessing và ablation phục vụ đánh giá bộ phân loại; giữ classification làm mục tiêu chính. Word Ngày 1 là snapshot cũ; bản kế hoạch/phân công 17 trang là đề xuất tổ chức mới nhất, không phải báo cáo học thuật cuối kỳ >=40 trang.
