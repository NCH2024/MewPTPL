# MewPTPL

Ứng dụng Flet cho Petit Planet trên Windows 10/11 x64. Ghi thao tác người chơi, học từ các phiên đã ghi và đối chiếu dự đoán với vùng bảo tồn. Ứng dụng chỉ chụp màn hình và dùng đầu vào hệ điều hành. Dữ liệu phiên, hồ sơ bảo tồn và model nằm trên máy của bạn.

**Mặc định là Dry-Run.** F10 ngắt bot, yêu cầu nhả phím và nút chuột do bot giữ, dừng ghi và yêu cầu hủy huấn luyện. Hãy thử phím này khi đang ở trong game. Chỉ dùng tự động hóa khi quy định của game cho phép. Nhận diện từ ảnh có thể sai, đặc biệt khi bị che màn hình hoặc đổi giao diện. Luôn giám sát khi chạy thật.

## Cài đặt

Mở PowerShell trong thư mục dự án sau khi cài Python 3.12 64-bit.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe main.py
```

Nếu chỉ ghi mẫu hoặc chạy model đã xuất, thay `requirements-train.txt` bằng `requirements.txt`. Muốn huấn luyện sau đó, cài thêm `requirements-train.txt` rồi mở lại ứng dụng. Nếu Windows báo thiếu DLL, kiểm tra Microsoft Visual C++ Redistributable x64.

Mặc định ONNX chạy CPU. Tùy chọn CUDA chỉ có tác dụng khi đã cài CUDA, cuDNN và ONNX Runtime GPU tương thích. Trong môi trường GPU, gỡ `onnxruntime` trước khi cài `onnxruntime-gpu==1.22.1`, tránh cài cả hai cùng lúc. Home hiển thị provider thực tế. PyTorch tự dùng GPU nếu bản PyTorch đang cài hỗ trợ và nhận diện được CUDA.

## Quy trình sử dụng

### 1. Ghi mẫu

1. Mở game dạng cửa sổ hoặc không viền. Đặt MewPTPL bên cạnh game. MSS chụp pixel đang hiển thị, gồm cả thông báo và cửa sổ đè lên game. Toàn màn hình độc quyền có thể cho ảnh đen.
2. Vào **Ghi**, làm mới danh sách, chọn cửa sổ game rồi chọn 5–10 FPS. Mặc định 8 FPS. Giữ cùng độ phân giải, tỉ lệ HUD và FPS giữa các phiên.
3. Chuyển về game. Dùng **F9** để bắt đầu hoặc kết thúc, **F8** để nghỉ hoặc tiếp tục. Có thể chuyển sang F7/F6 ở Model. Khi mất focus, phần ghi bỏ trạng thái phím đang giữ. Nhấn lại phím khi quay về.
4. Ghi nhiều phiên gồm đi lại, đứng yên, chỉnh camera, chặt cây, nhặt đồ, chăm hoa và đổi công cụ. Kiểm tra ảnh và log trước khi huấn luyện. Tránh nhập văn bản riêng tư khi đang ghi.

`datasets/<phiên>/actions.jsonl` giữ nguyên định dạng Phase 1. Mỗi dòng tham chiếu ảnh JPEG tối đa 960 × 540 qua `image`. Các trường còn lại gồm thời gian `t_ms`, tốc độ mục tiêu `fps`, phím và nút giữ `keys`, chuyển động con trỏ tương đối `mouse` cùng `events` dạng [thời điểm ms, tên, đang nhấn]. Trò chơi khóa con trỏ có thể làm sai lệch chuyển động camera. Sự kiện sau ảnh cuối có thể không được lưu.

### 2. Hiệu chỉnh vùng bảo tồn

- Chọn cửa sổ ở **Ghi**, dừng các tác vụ. Vào **Vùng cấm**, bấm **Chụp cửa sổ game**, chuyển sang game trong 12 giây, rồi quay về MewPTPL sau khi đã chụp.
- Chọn **Cắt bản đồ tham chiếu**, chạm hai góc bản đồ và lưu. Phóng to bằng cuộn chuột để chọn chính xác.
- Với bản đồ cố định, vùng vừa chọn đồng thời là nơi tìm vị trí khi chơi. Với minimap cuộn hoặc xoay, dùng bản đồ lớn làm ảnh tham chiếu, chụp lại cảnh chơi bình thường, chọn **Vị trí minimap khi chơi** và lưu hai góc. Chọn **Cuộn / xoay** trong phần Định vị và nhấn **Lưu cấu hình** ở cuối tab.
- Trên ảnh chụp cảnh chơi, chọn **Cắt biểu tượng người chơi**, khoanh sát biểu tượng trong minimap rồi lưu. Cần biểu tượng đủ khác biệt và nền bản đồ có chi tiết ổn định. Nếu biểu tượng thay đổi góc hoặc bị che, định vị có thể dừng.
- Với **Vùng cấm chữ nhật**, chạm hai góc trên bản đồ tham chiếu. Với **Vùng cấm đa giác**, chạm ít nhất ba đỉnh theo thứ tự quanh biên. Đặt tên và lưu. Dùng bút để sửa, hoàn tác để bỏ các đỉnh cuối, thùng rác để xóa.
- Với **Mốc trực quan**, đứng cạnh mốc, chụp và cắt vật đặc trưng. Mốc nhìn thấy sẽ chặn thao tác. Khi xác định được vị trí người chơi lúc đăng ký, phần mềm cũng bảo vệ một vòng quanh vị trí đó nếu mốc bị che. Mốc thiếu tọa độ chỉ là cảnh báo bổ sung. Cần vùng đã vẽ hoặc mốc có tọa độ để chạy thật.
- Chụp lại ở nhiều vị trí và chọn **Kiểm tra trên ảnh vừa chụp**. Kiểm tra cả phía trong, sát biên và phía ngoài. Chọn công cụ vẽ để xem chấm vị trí trên bản đồ. Xác nhận khoảng cách vùng đệm đủ lớn cho tầm tương tác và tốc độ di chuyển.
- Chỉnh ngưỡng chuyển động, thời gian kiểm tra, ngưỡng pixel và thời gian lùi theo cảnh thực tế. Nhấn **Lưu cấu hình**. Sau khi đổi độ phân giải, bản đồ, nhân vật hoặc HUD, kiểm tra và hiệu chỉnh lại trước khi chạy.

### 3. Huấn luyện

Trong **Model**, chọn một phiên hoặc tất cả phiên đã hoàn thành. Dùng nhiều phiên độc lập để kiểm chứng trên dữ liệu chưa học. Với một phiên, nên có tối thiểu 45 ảnh liên tục để chia tập. Đây chỉ là mức đủ chạy pipeline. Dữ liệu ngắn không chứng minh khả năng tự chơi.

- **MobileNetV3** tải trọng số ImageNet từ PyTorch ở lần dùng đầu. Có thể bật tinh chỉnh khối cuối trong nửa sau của quá trình học từ hai epoch trở lên.
- **CNN nhẹ** dùng khi offline, học từ đầu và có thể cần nhiều dữ liệu hơn.
- Để nhận diện biểu tượng tùy chọn, đặt ảnh cắt JPG, PNG hoặc WebP vào `data/external_images/<tên_lớp>/`. Cần `background/` và ít nhất một lớp khác, chẳng hạn `tree/`, `wood/` hoặc `flower/`. Bật **Học thêm biểu tượng** trước khi huấn luyện. Chọn vùng xuất hiện biểu tượng qua công cụ **Vị trí biểu tượng tương tác** ở tab Vùng cấm. Nhãn hiện trên Home để theo dõi.
- Theo dõi loss, F1 đa nhãn và sai số camera. Chỉ sử dụng model sau khi hoàn tất đối chiếu ONNX. Mỗi thư mục `models/<phiên>/` có `best.pt`, `model.onnx`, `metadata.json` và có thể có `icons.onnx`. Giữ các file này cùng nhau. Hủy huấn luyện có hiệu lực ở điểm kiểm tra tiếp theo.

Các nhãn điều khiển là phím và chuyển động. Nhịp ba lần chặt phải xuất hiện trong mẫu. Phần mềm không thể suy ra chắc chắn mục đích của mọi lần bấm hoặc đảm bảo luôn chặt đúng ba nhát.

### 4. Chạy và kiểm tra

Trong Model, chọn model và danh sách phím tương tác đã dùng khi ghi, cách nhau bằng dấu phẩy. WASD và Tab có vai trò riêng. Chọn rê tự do, giữ chuột phải để xoay hoặc tắt camera rồi bấm **Lưu điều khiển**.

Ở Home, chọn chế độ, bấm Bắt đầu và chuyển sang game trong 15 giây. Chờ đủ 8 khung hình cho dự đoán đầu tiên.

| Chế độ | Hoạt động |
|---|---|
| Dry-Run | Hiển thị dự đoán, kết quả lọc và trạng thái an toàn. Không gửi phím hoặc chuột. |
| Semi-Auto | Bạn di chuyển và xoay camera. Bot có thể tương tác và đổi công cụ. |
| Full-Auto | Bot có thể điều hướng, tương tác và thử gỡ kẹt. |

Hai chế độ thật dừng khi có cảnh báo vùng cấm, mất vị trí, mất focus, thay đổi khung cửa sổ, lỗi xử lý hoặc khung hình quá cũ. Nếu cần quay đầu, điều khiển thủ công ra xa rồi bấm Bắt đầu lại. Không có tự khởi động lại. Safety chỉ chặn lệnh do phần mềm tạo. Người chơi vẫn tự kiểm soát phím bấm của mình.

## Kiểm thử và ảnh xem trước

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe preview.py
```

Preview chỉ mở server loopback tạm thời, dùng Chromium headless và vô hiệu hóa chức năng Windows. Nếu CDN Flutter bị chặn, dùng gói npm cục bộ trước khi chạy lại preview.

```powershell
npm install --prefix ..\mew-preview --ignore-scripts canvaskit-wasm@0.40.0 roboto-fontface@0.10.0
$env:MEW_WEB_ASSETS = (Resolve-Path ..\mew-preview\node_modules).Path
```

[Home](docs/screenshots/home.png) · [Ghi](docs/screenshots/record.png) · [Vùng cấm](docs/screenshots/no-go-zone.png) · [Model](docs/screenshots/model.png) · [Home sáng](docs/screenshots/home-light.png)

Xem [SPEC.md](SPEC.md) để biết thuật toán, mặc định và các bước nghiệm thu trên Windows.
