# MewPTPL · Đặc tả vận hành

## Ranh giới hệ thống

- Python 3.12 x64, Windows 10/11, Flet 0.28.3, cửa sổ 380 × 780. Giao diện đọc trạng thái mỗi 200 ms. Worker ghi, suy luận, giám sát và tiến trình huấn luyện chạy riêng.
- Cửa sổ đích được xác định bằng HWND và PID. Chỉ nhận dữ liệu ảnh từ vùng client hiển thị qua MSS. Pynput nhận phím, chuột và phím tắt. SendInput là đường gửi thao tác duy nhất. Không đọc/ghi bộ nhớ game, chèn mã hoặc thay đổi tiến trình.
- Runtime điều phối ghi, chụp hiệu chỉnh, huấn luyện và điều khiển. Không ghi phiên trong lúc bot chạy. Cấu hình được lưu cục bộ ở `data/preferences.json`, ảnh hiệu chỉnh trong `data/safety_profiles/`. Chế độ chạy thật không được lưu.

## Phase 1 · Thu thập

Mỗi phiên có ảnh JPEG tối đa 960 × 540 và `actions.jsonl` nguyên bản. Không cần chuyển đổi phiên cũ. Tốc độ mục tiêu 5–10 FPS. Dữ liệu lấy tại thời điểm trước khi chụp ảnh. Các sự kiện nhấn nhanh thuộc khoảng từ mẫu trước tới mẫu hiện tại. Mất focus hoặc tạm nghỉ sẽ xóa trạng thái giữ phím ở recorder.

## Phase 2 · Kiểm soát an toàn

1. **Định vị.** ROI theo tỉ lệ cửa sổ. Bản đồ cố định cần tương quan nền tối thiểu 0,72. Minimap cuộn hoặc xoay dùng ORB, lọc cặp đặc trưng và RANSAC, yêu cầu ít nhất 12 điểm đồng thuận và tỉ lệ đồng thuận 65%. Mẫu người chơi cần điểm tối thiểu 0,82 và cách biệt với vị trí cạnh tranh. Vùng cấm dùng tọa độ chuẩn hóa trên bản đồ tham chiếu.
2. **Bảo tồn.** Mẫu mốc được so ở ba tỉ lệ 0,8 / 1 / 1,2 với ngưỡng 0,85 hoặc bằng ORB. Mốc nhìn thấy hoặc điểm nằm trong đa giác, kể cả biên, trả về BLOCKED. Mốc định vị được còn có vòng bảo vệ bán kính bằng khoảng đệm quanh điểm đăng ký. Bộ đệm mặc định 6% cạnh ngắn của bản đồ. Điểm gần vùng cấm hoặc sát biên bản đồ trả về WARNING. Cả hai trạng thái đều yêu cầu quay đầu thủ công.
3. **Kẹt.** Khi bot giữ lệnh di chuyển, so sánh ảnh xám 160 × 90 đã làm mờ, bỏ mép HUD, minimap và ROI biểu tượng. Theo mặc định, sau 1 giây nếu dưới 2% số pixel đổi quá 12 mức xám thì trả về STUCK. Hiệu ứng môi trường, rung camera hoặc cảnh ít tương phản có thể làm sai kết quả.
4. **Gỡ kẹt.** Chỉ Full-Auto, cần khoảng trống trên bản đồ ít nhất hai lần khoảng đệm và camera được bật. Nhả đầu vào, di chuyển ngược hướng trong khoảng 350 ms rồi xoay camera khoảng 200 ms. Kiểm tra lại vị trí trước từng bước. Dừng nếu cảnh báo hoặc quá ba lần liên tiếp. Khoảng trống trên bản đồ không chứng minh đường đi không có vật cản.
5. **Ưu tiên.** F10, lỗi, mất focus và mất định vị có quyền ngắt. Vùng cấm được xét trước kẹt, kẹt trước đề xuất của AI. Chỉ SAFE cho phép thực thi. Không đủ bằng chứng trả về UNKNOWN. Dry-Run tiếp tục hiển thị dự đoán kể cả khi lệnh sẽ bị chặn. Chế độ thật phải khởi động lại thủ công sau khi dừng.

Safety kiểm soát lệnh của bot. Nhận diện sai hoặc ngoài phạm vi quan sát vẫn có thể dẫn đến đánh giá sai vị trí. Không bảo đảm an toàn tuyệt đối bằng thị giác máy tính.

## Phase 3 · Học và thực thi

- Đầu vào gồm 8 ảnh RGB 224 × 224 đã chuẩn hóa ImageNet và 8 vector lịch sử. Mục tiêu là thao tác ở khoảng kế tiếp. Tách chuỗi khi đổi FPS hoặc cách nhau hơn hai chu kỳ lấy mẫu. Chia khoảng 80/20 theo phiên, với một phiên thì tách theo thời gian và bỏ khoảng đệm 8 ảnh.
- MobileNetV3-Small pretrained đóng băng ban đầu, tùy chọn tinh chỉnh khối cuối. CNN nhỏ offline học từ đầu. GRU 128 kết hợp hình ảnh và lịch sử. Đầu ra gồm logits phím giữ và nhấn nhanh, kể cả Tab và nút chuột, cùng hai số dịch chuyển camera chuẩn hóa theo 120 pixel. AdamW tối ưu BCE có trọng số và SmoothL1. Các nhãn chưa xuất hiện trong tập train bị vô hiệu hóa.
- Ảnh bổ sung phân theo thư mục lớp, dùng bộ phân loại độc lập trên ROI người dùng chỉ định. Nhãn biểu tượng có tính tham khảo, không tự cấp quyền tương tác.
- Chọn checkpoint theo loss validation thấp nhất. Xuất ONNX opset 17 với batch 1 cố định. Kiểm tra cấu trúc và so sánh đầu ra với PyTorch bằng atol 1e-4, rtol 1e-3. Chỉ công bố thư mục model sau khi các bước kiểm tra đạt.
- Vòng lặp lấy khung hình, kiểm tra an toàn, suy luận, xác nhận lại vị trí với ảnh mới khi có đề xuất gửi lệnh, lọc theo chế độ và thực thi. Ngưỡng nhị phân 0,65. Không gửi hai hướng đối nghịch. Semi-Auto chỉ tương tác và Tab. Dry-Run không khởi tạo bộ gửi lệnh.
- Kiểm tra focus và tuổi khung hình trước đầu vào. Watchdog kiểm tra mỗi 10 ms, ngắt nếu khung xử lý quá 500 ms. Đầu vào nhấn nhanh hết hạn sau khoảng 40 ms. Khi dừng, lỗi hoặc ngắt kết nối, nhả các phím bot sở hữu. Nếu Windows từ chối SendInput, phải tự kiểm tra lại trạng thái phím.

## Nghiệm thu tại máy Windows

1. Xác nhận ảnh đúng vùng client, phím nhanh không bị mất, F8/F9/F10 hoạt động khi game ở trước. Thử Alt+Tab và xem lại log.
2. Kiểm tra vị trí ước lượng trên ảnh thật ở nhiều góc, trong và ngoài vùng, sát biên, khi mốc bị che và khi minimap biến mất. Nếu kết quả sai, giữ Dry-Run và hiệu chỉnh lại.
3. Huấn luyện từ nhiều phiên thật. Kiểm tra F1, sai số camera và dự đoán khi chơi một tuyến khác. Chú ý phân biệt nhịp nhấn với giữ phím. Không suy ra độ chính xác thực tế từ mini-dataset kiểm thử.
4. Thử Semi-Auto trong vùng trống. Xác nhận bot không điều hướng, F10 nhả ngay phím đang giữ. Kiểm tra mất focus, đóng game và dừng khi không còn định vị.
5. Chỉ thử Full-Auto có giám sát sau các bước trên. Thử vật cản xa khu bảo tồn, quan sát lùi và xoay, thử F10 giữa chuỗi. Đo FPS, độ trễ và kiểm tra chuột với thiết lập camera thực tế.
