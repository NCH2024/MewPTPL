# MewPTPL sau khi quét bản đồ

Thực hiện theo thứ tự. Giữ riêng dữ liệu bản đồ, ảnh chơi không nhãn và phiên có nhãn thao tác. Các mục đã đánh dấu có bằng chứng từ dữ liệu ghi hoặc kiểm thử tự động. Thử trực tiếp trong game được ghi riêng.

## 1. Nghiệm thu bản đồ trên Windows

- [x] Bỏ tự động mở M, kéo thanh zoom và bấm +/−. Kiểm thử thao tác kéo bản đồ ở mức zoom do người dùng đặt và dừng khi mức đó thay đổi.
- [x] Kiểm tra ghép lại phiên quét cũ, đối chiếu kết quả với ảnh nháp và giữ nguyên bản tham chiếu có vùng cấm.
- [ ] Theo [hướng dẫn quét](README.md#2-bản-đồ-hành-tinh-m-và-vùng-bảo-tồn), mở M và zoom tối đa bằng tay, chạy quét trên Windows. Ghi độ phân giải, tỷ lệ giao diện, mức zoom, số góc đã lưu và số góc ghép được.
- [ ] Thử F10 giữa lúc kéo, chuyển cửa sổ và đóng M trong các lần quét riêng. Kiểm tra chuột đã nhả, không có lần kéo tiếp theo và các ảnh đã lưu vẫn ghép lại được.
- [ ] Đối chiếu bốn phía bờ biển, cầu tàu, quảng trường và những lô cây giống nhau với M. Chụp bù nơi thiếu. Nếu có đường đứt, cây lặp, sai vị trí công trình hoặc thiếu khu vực cần bảo tồn, giữ bản nháp và quét lại.
- [ ] Chỉ nhận bản đồ sau khi kiểm tra. Lưu một bản tham chiếu cho từng bố cục đảo. Khi đảo thay đổi, yêu cầu xác nhận lại các vùng trước khi dùng.

## 2. Định vị và vùng bảo tồn

- [ ] Lấy ảnh M mới tại các mốc đã biết, gồm cả mép bản đồ và điểm sát ranh giới. Đánh dấu thủ công vị trí thật, đo sai số định vị, ghi riêng các ảnh không định vị được.
- [ ] Hiệu chỉnh vùng đệm từ sai số đo được. Xác minh lại trên đảo thật.
- [x] Kiểm thử tự động từng quyền cấm, đi qua, tưới và thu hoạch ở hai phía ranh giới, tại vùng chồng lấn và trên phần xám.
- [ ] Xác minh cơ chế định vị khi đóng M bằng mốc nhìn thấy trong cảnh chơi và đối chiếu lại khi mở M. Nếu vị trí không rõ, quá cũ hoặc mâu thuẫn, trả UNKNOWN và khóa hành động. Giữ chế độ bản đồ M ở Dry-Run cho tới khi đạt yêu cầu này.

## 3. Phân loại dữ liệu ghi

- [x] Lập báo cáo theo phiên bằng `python -m ai.audit` về ảnh hỏng, trùng, thiếu nhãn, khoảng thời gian bị mất, phím, nút chuột, chuyển động chuột và sự kiện nhấn nhả. Giữ nguyên ảnh gốc và `actions.jsonl`.
- [x] Loại phiên quét riêng và cắt chuỗi học thao tác khi phát hiện ảnh M, kể cả ở khung đích.
- [ ] Kiểm tra các đoạn chuyển vào và ra khỏi M, menu và màn hình tải. Loại các đoạn còn sót khỏi chuỗi học thao tác.
- [ ] Dùng đoạn có nhãn đầu vào hợp lệ cho học bắt chước. Giữ ngữ cảnh trước và sau thao tác, gồm cả khoảng nghỉ đã xác minh. Kiểm tra cả chuột và `events` khi `keys` rỗng.
- [ ] Dùng ảnh chơi không có nhãn đáng tin cậy để hỗ trợ học đặc trưng hoặc gán nhãn vật thể. Không tự gán nhãn đứng yên. Thống kê riêng hiệu quả khi có và khi không dùng ảnh bổ trợ.
- [ ] Chia train, validation và test theo phiên trước khi tạo chuỗi. Kiểm tra ảnh gần trùng giữa các tập và báo cáo số mẫu theo từng hành vi.

## 4. Học và kiểm tra chuỗi thao tác

- [ ] Ghi đủ ví dụ tiếp cận cây, chặt ba nhát, dừng khi đã đủ, nhặt gỗ và trái. Phân biệt lúc hụt, bị chắn hoặc hết vật phẩm.
- [ ] Ghi riêng hái hoa, tưới hoa, đổi công cụ bằng Tab và các trường hợp cần bỏ qua. Đánh giá từng chuỗi hoàn chỉnh cùng số lần bấm thừa, thiếu hoặc sai công cụ.
- [ ] Huấn luyện bằng dữ liệu chơi thật. So sánh dự đoán PyTorch và ONNX trên cùng tập giữ lại, đo độ trễ khi mở game. Kiểm tra Dry-Run trên phiên chưa dùng để học.

## 5. Điều hướng và chạy có giám sát

- [ ] Lập tuyến thử ngắn tránh vùng cấm, hàng rào, bờ biển và địa hình chưa biết. Kiểm tra phát hiện kẹt, nhả phím và chỉ đổi hướng khi đã xác nhận có lối đi.
- [ ] Phát lại các tình huống mất focus, mất định vị, gặp vùng cấm và F10. Kiểm tra nhật ký phải có lý do chặn, không có lệnh bị cấm lọt qua và không còn phím bị giữ.
- [ ] Chỉ xem xét mở điều khiển thật sau khi kiểm tra độc lập lớp bảo vệ và định vị trong cảnh chơi. Thử Semi-Auto dưới giám sát trước khi đánh giá Full-Auto.
