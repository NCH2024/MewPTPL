# Kiểm tra và khắc phục sau vòng 03

Theo [đánh giá V1–V3](VAN_DE_NHAN_DIEN_V1_V3.txt). Mốc ban đầu là main tại a994ad8, gồm vòng 3 tại 9f3b721. Ô đánh dấu cần bằng chứng. Tách hoàn thành mã nguồn khỏi đạt chỉ tiêu mô hình.

## A · Nền tảng và hồi quy trước huấn luyện

- [x] Đối chiếu Git cục bộ, lịch sử vòng 3, báo cáo, GPU và thư viện. Máy nhận RTX 3050, môi trường ban đầu chạy CPU.
- [x] VĐ-07 · Giữ toàn bộ mẫu HUD hợp lệ dù có hơn 48 ảnh vật thể. Kiểm tra HUD Nhặt và công cụ.
- [x] VĐ-03 · Dùng cùng phép giữ tỷ lệ và đệm xám khi học và dự đoán. Đổi ngược khung, loại phần đệm, kiểm tra 16:9 và 20:9, giữ đường đọc ONNX vòng 3.
- [x] VĐ-07 · Kiểm tra các nút bản đồ và thanh zoom, đo lại toàn bộ 1.376 ảnh tưới, kiểm tra cả ảnh M đã xác minh và ảnh zoom lớn.
- [x] VĐ-01 · Ghi thời điểm trước và sau chụp, bảo toàn nhấn nhanh, cảnh báo thiếu tín hiệu sau 10 giây, lưu ảnh tâm 320 × 240 trước khi thu nhỏ khi tương tác.
- [ ] VĐ-01 · Đo trên phiên mới. P95 chụp ≤ 35 ms, lệch ảnh và sự kiện ≤ 60 ms, không thiếu nhãn trong phiên thao tác.
- [x] VĐ-05/08 · Tách biểu tượng 2D khỏi cảnh 3D. Bảo toàn khóa pilot, không phát lệnh, không đổi dữ liệu giữ riêng và không suy đoán tọa độ khi đóng M.
- [x] Kiểm tra lại ba tập 28, 20, 14 ảnh, độ trễ CPU, kiểm thử tự động và Git từ xa.

## B · Vòng 04A, nhận diện

- [ ] VĐ-02/03 · Đầu phát hiện stride 4, tâm Gaussian, kích thước, độ lệch, NMS theo lớp 0,45. Kiểm thử hai thân cây liền nhau và nhiều người.
- [ ] VĐ-02/03 · Gán nhãn 60–80 cảnh cây xa và dày từ tập học, thêm NPC, trong nhà và góc xa. Giữ các tập so sánh tách biệt.
- [ ] VĐ-04/05 · Kiểm tra tre, xương rồng trên 15–20 ảnh dương độc lập mỗi lớp. Tách gỗ, mảnh gỗ, trái rơi và trạng thái luống. Mỗi lớp mới cần 30 ảnh học và 15 ảnh kiểm tra trước khi học điều khiển. Lập danh sách thiếu cho phao, cá, bọ và sinh vật biển.
- [ ] VĐ-07 · Phân cảnh 5 lớp và HUD có nhãn kiểm chứng, F1 ≥ 98%, không nhầm M khi tưới.
- [ ] Đo trên dữ liệu độc lập. Thân cây P ≥ 75%, R ≥ 65%, F1 ≥ 70%, P95 CPU ≤ 30 ms. Nhân vật F1 ≥ 88% trên PC và ≥ 45% trên video. Mục tiêu sau tối ưu là R thân cây ≥ 68%, F1 ≥ 72%, F1 tổng ≥ 82%.

## C · Vòng 04B, hành vi và tối ưu

- [ ] VĐ-08 · Ba phiên có nhật ký 4–6 phút, 10 FPS gồm cây, hoa, hỗn hợp tuyến mới. Khóa phiên cuối ngay từ đầu. Giữ khóa phiên 17:55.
- [ ] VĐ-06 · GRU nhận HUD, công cụ, vị trí và kích thước mục tiêu, biến thiên đặc trưng. Tách giữ, bắt đầu nhấn (focal loss, chấm đúng khung và ±1), hướng và biên độ camera. Cân bằng đoạn rẽ.
- [ ] Tách nhánh chạy thử ngoại tuyến khỏi mô hình đang dùng. Nạp theo lô, đệm 16 đặc trưng, một lần chạy mạng ảnh. Đánh giá tương thích GPU, AMP, ONNX tối ưu, đo RAM, VRAM và độ trễ thực tế trước khi chọn cấu hình. Mục tiêu toàn trình ≤ 6 ms GPU hoặc ≤ 18 ms CPU.
- [ ] Chỉ xem xét điều khiển khi giữ và F1 gộp ≥ 65%, F1 nhấn F ≥ 55% và thừa ≤ 20, nhấn trái ≥ 45%, chiều camera ≥ 70%, đạt các mục an toàn và định vị độc lập. Không tự gỡ khóa.

## Kết quả nhóm A

- GitHub và máy trùng a994ad8 tại lúc bắt đầu. Tệp mô hình R01 và R03 đều có `pilot: true`.
- Cùng 1.376 ảnh tưới, báo nhầm M giảm từ 7 xuống 0. Nhận đủ 222/222 ảnh quét bản đồ, gồm 126 ảnh zoom lớn và 96 ảnh thu nhỏ.
- PC giữ nguyên 51/87 và 36/76 vùng đúng. Video 353 × 159 tăng từ 3 lên 4/47, thừa 9. F1 video 13,3%. Tệp R03 cũ giữ phép co ban đầu trên PC 16:9 để tránh đổi phân bố đầu vào, áp dụng đệm viền cho tỷ lệ khác. Tệp mới đánh dấu `preprocess=letterbox` áp dụng cho mọi tỷ lệ.
- Đo 84 lần trên 28 ảnh PC, P50 19,96 ms và P95 21,72 ms CPU riêng nhận diện. Kết quả cục bộ trong `datasets/check_v3/metrics.json`. 114 kiểm thử đạt. Chưa đo P95 của phiên ghi thật sau sửa.
