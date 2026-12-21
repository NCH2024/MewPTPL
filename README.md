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

**Kiểm tra dữ liệu trước khi ghi dài.** Ghi thử khoảng 10 giây, giữ W, nhả phím, di chuyển và nhấp chuột rồi nhấn F10. Xem số ảnh có phím hoặc nút chuột, số ảnh rê chuột và độ dịch chuyển gần nhất. “Bổ sung” đếm các chuyển trạng thái mà Windows phát hiện ngoài sự kiện đã ghi. Bộ ghi chỉ đối chiếu trạng thái các phím điều khiển và vị trí con trỏ khi phiên đang ghi và cửa sổ đích ở phía trước. Thao tác ngắn có thể bị bỏ sót nếu nguồn sự kiện không hoạt động. Không có phím hoặc nút chuột sau khoảng 5 giây ảnh ở FPS mục tiêu sẽ hiện cảnh báo. Luôn thử F10 với game đang ở phía trước.

Chạy `.\.venv\Scripts\python.exe -m ai.audit` để kiểm tra các phiên đã ghi. Báo cáo nằm ở `datasets/audit.md`, chi tiết từng lỗi ở `datasets/audit.json`. Báo cáo chỉ đọc ảnh và nhãn gốc.

### 2. Bản đồ hành tinh M và vùng bảo tồn

**Quét bản đồ tự động** chỉ kéo chuột trái trên bản đồ đã mở. Người chơi tự mở M và đặt zoom tối đa trước khi bắt đầu. Ứng dụng không bấm M, nút +/− hay kéo thanh zoom. F10 dừng quét.

1. Đặt game ở chế độ cửa sổ 16:9 từ 960 × 540, để trọn cửa sổ trên màn hình và tránh cửa sổ ghim che game. Dừng ghi, huấn luyện hoặc chạy bot. Trong **Ghi**, chọn cửa sổ **PetitPlanet** hoặc **Petit Planet**. Trong game, mở **M**, zoom tối đa rồi chờ ảnh đứng yên.
2. Vào **Vùng cấm → Bản đồ hành tinh · M**, nhấn **Quét bản đồ tự động** rồi chuyển về game trong 15 giây. Để yên chuột. Ứng dụng ghi nhận mức zoom do bạn đặt và dừng nếu phát hiện zoom thay đổi. Bạn tự xác nhận mức tối đa.
3. Bộ quét tìm mép trái và mép trên, kéo luân phiên từng hàng và đợi ba ảnh ổn định rồi mới lưu. Khi địa hình ngừng dịch chuyển trong lúc kéo hoặc trùng mép của hàng trước, bộ quét chuyển hàng. Nếu chưa rõ mép, có thể có một lần kéo thăm dò. Ứng dụng xác nhận bằng cách chụp lại tại chỗ. Khi ghép, ứng dụng dùng thứ tự hàng trong `scan.json` và phần ảnh chồng lấn để tránh nối nhầm các vùng giống nhau. Mất focus, đổi kích thước cửa sổ, mất M, lặp góc hoặc không xác nhận được hướng kéo sẽ dừng quét. Giới hạn là 144 góc, 20 bước tìm mỗi mép ban đầu. **Số góc ghép được không cho biết đã phủ hết đảo.**
4. Trong **Lần quét hoặc phiên ghi**, chọn **Quét** để ghép lại PNG đã lưu, kể cả lần bị ngắt, hoặc **Ghi** để tìm ảnh M trong phiên JPEG cũ. Bấm **Ghép từ ảnh đã lưu**. Với phiên ghi, ứng dụng đọc mỗi ảnh thứ tư và chọn lúc bản đồ đứng yên. Để bù một góc còn thiếu, mở M ở cùng mức zoom, chừa nhiều địa hình chung với ảnh cũ, bấm **Chụp cửa sổ game**, chuyển về game trong 12 giây rồi chọn **Thêm góc M vừa chụp**. Góc thêm thủ công chỉ nằm trong phiên chỉnh sửa hiện tại.
5. Nếu đã có bản nháp, chọn lần quét rồi bấm **Mở bản nháp đã lưu** để bỏ qua bước ghép. Phóng to và kiểm tra đường, cầu thang, bờ biển và các hàng cây giống nhau. Phần xám chưa có ảnh. Chỉ nhóm ảnh lớn nhất khớp được với nhau mới xuất hiện. Tên nhân vật có thể còn in trên nhiều góc.
6. Chọn **Lưu và dùng bản đồ** khi chưa có vùng hoặc mốc định vị. Khi bản đồ M cũ có vùng hoặc mốc định vị, chọn **Xem trước vùng trên bản mới**. Kiểm tra từng đường viền rồi bấm **Xác nhận lưu bản đồ**. Nếu thấy sai, bấm **Bỏ bản nháp** để giữ bản đồ cũ. Ứng dụng từ chối chuyển nếu thiếu bằng chứng địa hình hoặc vùng rơi vào phần chưa quét. Cấu hình trước khi thay bản đồ được sao lưu cạnh ảnh cũ trong `data/safety_profiles/` với đuôi `.previous.json`.
7. Kiểm tra dòng **Đang dùng bản đồ M** và kích thước ảnh. Trong **Kiểm tra góc M**, ưu tiên các góc ghi **Có nhân vật**. Nếu chưa định vị được, mở M ở mức zoom đã dùng, đưa tên và mũi tên nhân vật vào giữa ảnh rồi chụp lại. Kết quả UNKNOWN có thể xuất hiện khi nhân vật ở khu vực chưa phân loại dù bản đồ đã lưu và có tọa độ.

Khi phóng to cửa sổ MewPTPL, các tab tự chuyển sang hai cột. Trong **Vùng cấm**, chọn nguồn ảnh và điều khiển quét ở bên trái, xem bản nháp và vẽ vùng ở bên phải. Kích thước cửa sổ MewPTPL có thể thay đổi độc lập với game. Giữ nguyên kích thước cửa sổ game trong suốt lần quét.

Ảnh tự quét nằm trong `data/safety_profiles/scans/<lần quét>/`. Sau khi nhận diện được M, ứng dụng lưu các góc `tile_*.png` chuẩn hóa 960 × 540 và nhật ký `scan.json`. Khi quét bị ngắt, xem nguyên nhân (`error`), bước đang chạy (`step`), kích thước cửa sổ (`size`) và vị trí thanh zoom (`slider_y`). Khi báo lệch con trỏ, để yên chuột và kiểm tra xem cửa sổ game có bị che hay mất tiêu điểm. Các lần quét cũ vẫn có thể được ghép lại. `draft.png` là kết quả ghép từ các góc tự quét. Các ảnh này nằm ngoài `datasets/`, không sinh `actions.jsonl` và không được đưa vào tập học thao tác. Xem [checklist sau khi quét](CHECKLIST.md).

#### Đánh dấu vùng bảo tồn

1. Chọn **Vẽ vùng chữ nhật** hoặc **Vẽ vùng đa giác**, chọn quyền, đánh dấu trên bản đồ, đặt tên rồi bấm **Lưu lựa chọn**. Chỉnh vùng đệm và bấm **Lưu cấu hình**. Kiểm tra chấm định vị qua **Kiểm tra góc M** ngay sau khi ghép hoặc chụp ảnh M mới rồi bấm **Kiểm tra trên ảnh vừa chụp**.
2. Đỏ là cấm, vàng chỉ đi qua, xanh lam chỉ tưới và xanh lá được farm. Vùng cấm có ưu tiên cao nhất. Khi không khớp, không có vùng phân loại hoặc có nhiều quyền chồng lấn, kết quả là UNKNOWN. Chấm định vị là ước lượng từ tên và mũi tên cam, có thể sai khi giao diện thay đổi hoặc có vật che.

**Chế độ M chỉ để kiểm tra và Dry-Run.** Các quyền là nhãn trên bản đồ. Bản đồ đã đóng không còn cung cấp tọa độ, nên không dùng vị trí cũ để phát lệnh. Semi-Auto và Full-Auto bị khóa với bản đồ M. Không dùng ảnh M làm minimap.

#### Chế độ cũ dành cho game có minimap thường trực

- Chọn cửa sổ ở **Ghi**, dừng các tác vụ. Vào **Vùng cấm**, bấm **Chụp cửa sổ game**, chuyển sang game trong 12 giây, rồi quay về MewPTPL sau khi đã chụp.
- Chọn **Cắt bản đồ tham chiếu**, chạm hai góc bản đồ và lưu. Phóng to bằng cuộn chuột để chọn chính xác.
- Với bản đồ cố định, vùng vừa chọn đồng thời là nơi tìm vị trí khi chơi. Với minimap cuộn hoặc xoay, dùng bản đồ lớn làm ảnh tham chiếu, chụp lại cảnh chơi bình thường, chọn **Vị trí minimap khi chơi** và lưu hai góc. Chọn **Cuộn / xoay** trong phần Định vị và nhấn **Lưu cấu hình** ở cuối tab.
- Trên ảnh chụp cảnh chơi, chọn **Cắt biểu tượng người chơi**, khoanh sát biểu tượng trong minimap rồi lưu. Cần biểu tượng đủ khác biệt và nền bản đồ có chi tiết ổn định. Nếu biểu tượng thay đổi góc hoặc bị che, định vị có thể dừng.
- Với **Vùng cấm chữ nhật**, chạm hai góc trên bản đồ tham chiếu. Với **Vùng cấm đa giác**, chạm ít nhất ba đỉnh theo thứ tự quanh biên. Đặt tên và lưu. Dùng bút để sửa, hoàn tác để bỏ các đỉnh cuối, thùng rác để xóa.
- Với **Mốc trực quan**, đứng cạnh mốc, chụp và cắt vật đặc trưng. Mốc nhìn thấy sẽ chặn thao tác. Khi xác định được vị trí người chơi lúc đăng ký, phần mềm cũng bảo vệ một vòng quanh vị trí đó nếu mốc bị che. Mốc thiếu tọa độ chỉ là cảnh báo bổ sung. Cần vùng đã vẽ hoặc mốc có tọa độ để chạy thật.
- Chụp lại ở nhiều vị trí và chọn **Kiểm tra trên ảnh vừa chụp**. Kiểm tra cả phía trong, sát biên và phía ngoài. Chọn công cụ vẽ để xem chấm vị trí trên bản đồ. Xác nhận khoảng cách vùng đệm đủ lớn cho tầm tương tác và tốc độ di chuyển.
- Chỉnh ngưỡng chuyển động, thời gian kiểm tra, ngưỡng pixel và thời gian lùi theo cảnh thực tế. Nhấn **Lưu cấu hình**. Sau khi đổi độ phân giải, bản đồ, nhân vật hoặc HUD, kiểm tra và hiệu chỉnh lại trước khi chạy.

### Popup và khung nhận diện trên Windows

1. Mở Petit Planet ở chế độ cửa sổ hoặc cửa sổ không viền. Ở **Ghi**, chọn đúng cửa sổ game. Chọn mô hình ONNX trong **Model**.
2. Ở **Home**, chọn **Dry-Run**, bật **Popup dự đoán trên game** và **Khung và nhãn đối tượng**. Nhấn **Bắt đầu**. Cửa sổ chính tự thu nhỏ và tạm bỏ ghim. Chuyển về game trong 15 giây. Không cần mở M.
3. Popup né chuột và hiển thị dự đoán sau 8 khung hình. Khi chưa thấy M, trạng thái khóa lệnh vẫn cho phép quan sát. Dry-Run không gửi phím hoặc chuột. **F10** dừng và khôi phục cửa sổ chính. Đổi kích thước game hoặc chuyển ứng dụng sẽ dừng phiên. Khung quá 300 ms bị ẩn.

Nhãn xanh khoanh vật thể trong cảnh (kèm mã theo dõi ngắn hạn `#01`, `#02`… tự xóa khi đổi cảnh hoặc mở M). Nhãn vàng chỉ biểu tượng `HUD` và vật rơi (`Khúc gỗ`, `Mảnh gỗ`), nhãn xanh dương chỉ dấu hiệu nước (`Bóng cá`, `Phao câu`). Khi Home hiện **ONNX vùng**, mô hình riêng chạy trên CPU ở 448 × 256 để tìm nhân vật (hỗ trợ nhiều nhân vật có kích thước tương đương), thân cây, tre, luống hoa và xương rồng. Khung luống hoa có thể bao gồm nhiều cây. Điểm trên nhãn là trung bình tín hiệu trong vùng được chọn hoặc độ tương đồng với ảnh mẫu. Điểm 0,99 vẫn có thể sai, nhất là khi vật bị che, ở xa hoặc sát nhau. Các khung chỉ dùng để quan sát trong Dry-Run và không điều khiển game.

Ngay cả khi chưa mở Petit Planet, bạn có thể chọn mô hình ở **Model**, quay về **Home → Quan sát ngoại tuyến**, chọn một phiên đã ghi (ngoài `datasets/holdout/`) và nhấn **Quan sát phát lại**. Bảng **Nhận diện trực tiếp** hiển thị ảnh khung hình đã vẽ nhãn, thông tin đầu vào, danh sách đối tượng kèm tọa độ `320 × 180`, ngữ cảnh (cảnh, công cụ, mục tiêu gần nhất), top-3 ứng viên hành động, thao tác người chơi đã ghi, độ trễ `P50/P95` và đảm bảo `0 lệnh gửi`.

Ảnh mẫu nằm cục bộ ở `data/overlay/<tên nhãn>/*.png`, tách riêng khỏi ảnh huấn luyện. Cắt sát một đối tượng trên ảnh ghi 960 × 540, từ 16 × 12 tới 600 × 450 px. Đặt tên thư mục bắt đầu bằng `HUD ` cho mẫu giao diện. Đợt chạy kế tiếp nạp tối đa 48 mẫu đầu theo tên. Máy chưa có mẫu vẫn xem được popup dự đoán. Mẫu cá nhân không kèm theo kho Git.

#### Huấn luyện riêng cho các khung nhận diện

Lưu tệp `datasets/vision_01/train.json` theo cấu trúc dưới đây. Mỗi ảnh có đường dẫn tính từ `datasets/` và danh sách các khung theo thứ tự mã lớp từ 0, trái, trên, phải, dưới trên hệ tọa độ 320 × 180. Ghi đủ các vật nhìn thấy. Dùng danh sách rỗng cho cảnh không có vật cần học. Các ảnh không cần nhãn phím. Dành riêng phiên khác để đánh giá.

```json
{"labels":["Nhân vật","Thân cây","Tre","Luống hoa","Xương rồng"],"items":[{"image":"ten_phien/0000123.jpg","boxes":[[0,141,65,179,145],[1,30,52,76,139]]}]}
```

Sau khi cài `requirements-train.txt`, chạy `.venv\Scripts\python.exe -m ai.train_objects datasets/vision_01/train.json datasets/vision_01/run2`. Lần đầu torchvision cần tải trọng số MobileNetV3-Small nếu chưa có trong bộ nhớ đệm. Nên bắt đầu với một tập nhỏ vì các đặc trưng được giữ trong RAM. Sau khi có dòng `Verified ONNX`, sao lưu cặp tệp cũ rồi chép cả `objects.onnx` và `objects.json` vào `data/overlay/regions/`. Bắt đầu lại Dry-Run để nạp cặp tệp mới. Khi không có cả hai tệp, ứng dụng dùng ảnh mẫu như trước. Tệp mô hình và ảnh huấn luyện chỉ lưu trên máy.

Để chấm ngoại tuyến khung dự đoán trên lưới 320 × 180 theo ngưỡng IoU ≥ 0,50 (không cần mở game và tự từ chối phiên trong `datasets/holdout/`), chạy `.venv\Scripts\python.exe -m ai.evaluate_regions <annotations.json> <thư_mục_xuất>`. Để học và đối chiếu bộ phân loại biểu tượng cây/hoa nền trong suốt tách biệt khỏi phiên chơi, chạy `.venv\Scripts\python.exe -m ai.plant_icons <thư_mục_từ_điển>`. Xem lộ trình 16 bước và mẫu nhật ký phiên chơi tại [docs/KE_HOACH_HUAN_LUYEN.md](docs/KE_HOACH_HUAN_LUYEN.md).

Lớp nổi là cửa sổ Windows riêng cho phép nhấp xuyên. Khi khởi động, ứng dụng kiểm tra đường chụp MSS bằng ô màu nhỏ. Nếu Windows không cho tách lớp nổi khỏi ảnh đầu vào, tắt **Popup dự đoán trên game** để xem trong Home. Chế độ toàn màn hình độc quyền có thể che lớp nổi.

### 3. Huấn luyện

- Muốn giữ riêng một phiên kiểm thử, tạo tệp `datasets/holdout/<tên thư mục phiên>.txt`. Tệp có thể ghi lý do giữ riêng. Tab Model sẽ bỏ qua phiên này kể cả khi chọn tất cả. Bộ chia dữ liệu cũng từ chối nếu nhận trực tiếp đường dẫn tới phiên đó. Xóa tệp đánh dấu khi kết thúc đợt kiểm thử và muốn đưa phiên vào tập học.
- Với mô hình thử nghiệm có `pilot: true` trong `metadata.json`, ứng dụng chỉ cho phép Dry-Run. Tab Model hiển thị riêng F1 khi dùng lịch sử dự đoán (`self_f1`) và khi có thao tác thật trước đó. F1 đo độ khớp nhãn phím và nút chuột. Để đánh giá hoàn thành kỹ năng, cần kiểm tra cả chuỗi và kết quả trong game.

Trong **Model**, chọn một phiên hoặc tất cả phiên có thao tác. Danh sách bỏ qua phiên không có phím hoặc nút chuột dùng được cho mô hình. Ảnh gốc vẫn được giữ lại. Dùng nhiều phiên độc lập để kiểm chứng trên dữ liệu chưa học. Với một phiên, nên có tối thiểu 45 ảnh liên tục để chia tập. Đây chỉ là mức đủ chạy pipeline. Dữ liệu ngắn không chứng minh khả năng tự chơi.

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
.\.venv\Scripts\python.exe -m pytest -q --capture=sys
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
