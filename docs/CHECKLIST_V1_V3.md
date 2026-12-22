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

- [x] VĐ-02/03 · Đầu phát hiện stride 4, tâm Gaussian, kích thước, độ lệch, NMS theo lớp 0,45. Kiểm thử hai thân cây liền nhau và nhiều người.
- [x] VĐ-02 · Gán nhãn thêm 64 ảnh trong kho học, gồm 316 thân cây. Tách các phiên hiệu chỉnh và kiểm tra đối chiếu.
- [ ] VĐ-03 · Thu thêm cảnh nhiều người, NPC có trang phục khác, trong nhà và góc xa.
- [ ] VĐ-04/05 · Kiểm tra tre, xương rồng trên 15–20 ảnh dương độc lập mỗi lớp. Tách gỗ, mảnh gỗ, trái rơi và trạng thái luống. Mỗi lớp mới cần 30 ảnh học và 15 ảnh kiểm tra trước khi học điều khiển. Lập danh sách thiếu cho phao, cá, bọ và sinh vật biển.
- [ ] VĐ-07 · Phân cảnh 5 lớp và HUD có nhãn kiểm chứng, F1 ≥ 98%, không nhầm M khi tưới.
- [ ] Đo trên dữ liệu độc lập. Thân cây P ≥ 75%, R ≥ 65%, F1 ≥ 70%, P95 CPU ≤ 30 ms. Nhân vật F1 ≥ 88% trên PC và ≥ 45% trên video. Mục tiêu sau tối ưu là R thân cây ≥ 68%, F1 ≥ 72%, F1 tổng ≥ 82%.

## C · Vòng 04B, hành vi và tối ưu

- [x] VĐ-08 · Thêm loại phiên, nhật ký và khóa phiên hỗn hợp trước khi tạo actions.jsonl. Giữ khóa phiên 17:55.
- [ ] VĐ-08 · Ghi thật ba phiên có nhật ký 4–6 phút, 10 FPS gồm cây, hoa, hỗn hợp tuyến mới.
- [x] VĐ-06 · Viết và kiểm thử ngoại tuyến GRU nhận HUD, công cụ, vị trí và kích thước mục tiêu, biến thiên đặc trưng. Tách giữ, bắt đầu nhấn (focal loss, chấm đúng khung và ±1), hướng và biên độ camera. Cân bằng đoạn rẽ.
- [x] Tách thử nghiệm khỏi mô hình đang dùng. Nạp theo lô, đệm 16 đặc trưng, một lần chạy mạng ảnh mỗi khung. Kiểm tra GPU, AMP khi học và ONNX tối ưu trên CPU/GPU.
- [ ] Học và chấm hành vi bằng dữ liệu thật sau khi bổ sung phiên. Đo RAM, VRAM và độ trễ khi chạy cùng game. Mục tiêu toàn trình ≤ 6 ms GPU hoặc ≤ 18 ms CPU.
- [ ] Chỉ xem xét điều khiển khi giữ và F1 gộp ≥ 65%, F1 nhấn F ≥ 55% và thừa ≤ 20, nhấn trái ≥ 45%, chiều camera ≥ 70%, đạt các mục an toàn và định vị độc lập. Không tự gỡ khóa.

## Kết quả nhóm A

- GitHub và máy trùng a994ad8 tại lúc bắt đầu. Tệp mô hình R01 và R03 đều có `pilot: true`.
- Cùng 1.376 ảnh tưới, báo nhầm M giảm từ 7 xuống 0. Nhận đủ 222/222 ảnh quét bản đồ, gồm 126 ảnh zoom lớn và 96 ảnh thu nhỏ.
- PC giữ nguyên 51/87 và 36/76 vùng đúng. Video 353 × 159 tăng từ 3 lên 4/47, thừa 9. F1 video 13,3%. Tệp R03 cũ giữ phép co ban đầu trên PC 16:9 để tránh đổi phân bố đầu vào, áp dụng đệm viền cho tỷ lệ khác. Tệp mới đánh dấu `preprocess=letterbox` áp dụng cho mọi tỷ lệ.
- Đo 84 lần trên 28 ảnh PC, P50 19,96 ms và P95 21,72 ms CPU riêng nhận diện. Kết quả cục bộ trong `datasets/check_v3/metrics.json`. 114 kiểm thử đạt. Chưa đo P95 của phiên ghi thật sau sửa.

## Kết quả thử nghiệm 04A

Kiểm tra sau khi ghép các thay đổi gồm 125 bài pytest đạt, 12 cảnh báo liên quan đến xuất mô hình, Ruff đạt và pip check đạt trong cả hai môi trường. Chưa kiểm thử trực tiếp với game đang chạy.

Đo tại IoU ≥ 0,50 và ghép mỗi dự đoán với tối đa một vùng cùng lớp. Mỗi ô là F1 gộp và số vùng khớp trên tổng số vùng đã đánh dấu. Các tập này đã dùng ở các vòng trước. Phương án chỉ đổi thân cây được thử sau khi xem lỗi theo lớp nên cần kiểm chứng thêm trên tuyến mới.

| Bộ ảnh | R03 sau nhóm A | Bản 1 | Bản 2 | R03 chỉ đổi thân cây sang bản 2 |
|---|---:|---:|---:|---:|
| PC không thao tác · 28 | 68,9% · 51/87 | 46,2% · 27/87 | 43,3% · 37/87 | 69,7% · 54/87 |
| PC có sẵn · 20 | 55,0% · 36/76 | 55,2% · 29/76 | 53,3% · 40/76 | 62,9% · 44/76 |
| Wony Lee · 14 | 13,3% · 4/47 | 11,3% · 3/47 | 22,2% · 6/47 | 21,4% · 6/47 |

- Bản 1 học 164 ảnh, 28 epoch. Bản 2 học lại từ đầu với 138 ảnh, 42 epoch. Dành riêng 26 ảnh của 17:40:18 và 17:50:44 để chọn ngưỡng cho bản 2. Kiểm tra nội dung tệp không thấy ảnh trùng giữa năm tập học, hiệu chỉnh và ba tập đối chiếu. Một số phiên nguồn của hai bộ PC trùng nhau nên báo cáo riêng từng bộ.
- Dùng MobileNetV3-Small có sẵn trên máy để thử trên GPU 4 GB. Đầu vào 512 × 288, lưới 128 × 72, vector 256 chiều, ngưỡng phụ cho nhân vật 0,85. Hiệu chỉnh bản 2 cho nhân vật 0,20, thân cây 0,225 và luống hoa 0,175.
- Trên 28 ảnh, bản 2 khớp 12/28 thân cây, thừa 5, P 70,6%, R 42,9%, F1 53,3%. Trên 20 ảnh, khớp 21/42, thừa 15, F1 53,8%. Luống hoa trên hai bộ chỉ đúng 3/31 và 1/14, thừa 37 và 19. Nhân vật trên video đúng 4/35, thừa 1, F1 20%. Giữ R03 trong ứng dụng. Hai mạng chạy cùng lúc ở phép thử thay lớp, chưa đạt mục tiêu một lượt suy luận.
- Ảnh dự đoán và `scores.json` nằm tại `datasets/pre04/run2/{noinput,check,reel}_{cpu,gpu,tree}/`. Ví dụ `check_tree/011.png` tách được hai cây xa cạnh nhau. Ảnh, trọng số, nhãn riêng và nhật ký chỉ lưu tại máy.

## CUDA và độ trễ

Chạy `.\.venv-cu126\Scripts\python.exe main.py` rồi bật **Ưu tiên CUDA khi suy luận** ở tab Model. Môi trường GPU dùng Python 3.12, PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126 và ONNX Runtime GPU 1.22.0. Giữ nguyên `.venv` với ORT CPU 1.22.1. Tệp `requirements-cu126.txt` dành riêng cho môi trường GPU Windows x64.

- Cả ba mạng ONNX chạy bằng CUDAExecutionProvider trên RTX 3050. So sánh 20 đầu vào mỗi mạng sau khi tắt TF32. Sai khác tuyệt đối lớn nhất lần lượt là 0,00000453 với hành vi R03, 0,00000477 với vùng R03 và 0,00001145 với bản 2. Số TP, FP và FN bản 2 trùng nhau trên CPU và GPU ở cả ba bộ. Huấn luyện dùng AMP, đỉnh bộ nhớ tensor CUDA do PyTorch ghi nhận 256,8 MiB, chưa bao gồm toàn bộ tiến trình và game.
- Đo ngoại tuyến 80 khung liên tiếp phiên 14:35:09, bỏ 10 khung đầu khi đo tốc độ. R03 cho cùng hành động dự đoán và tập nhãn trên mỗi khung. P50/P95 nhận diện và hành vi R03 là 37,01/41,51 ms CPU và 27,11/32,70 ms GPU. Riêng bản 2 kèm HUD và theo dõi, chưa chạy GRU, là 21,42/24,44 ms CPU và 14,18/17,77 ms GPU. Không tính chụp màn hình hoặc vẽ lớp phủ.

## Việc cần ghi tiếp

Chọn game trong tab **Ghi** rồi chọn loại phiên, kiểm tra 10 FPS. Nhấn F9 khi đã chuyển sang game. Sau 10 giây kiểm tra bộ đếm ảnh có phím. Dừng bằng F9 hoặc F10. Đóng tệp CSV trong Excel trước khi dừng để ứng dụng có thể bổ sung dòng mới. Điền mốc thời gian và kết quả thực tế vào `datasets/NHAT_KY_PHIEN.csv`.

1. **Cây và vật rơi** · Chặt ba nhát, nhặt gỗ và trái, đi ngang cây không chặt, có cả nhát hụt.
2. **Hoa, tưới và đổi công cụ** · Dùng Tab, tưới, hái, bỏ qua luống đã chăm. Ghi rõ kết quả từng đoạn.
3. **Hỗn hợp · khóa kiểm thử** · Chọn tuyến mới có cả cây và hoa. Giữ nguyên tệp khóa trong `datasets/holdout/`. Không dùng phiên này để học hoặc chọn ngưỡng.

Mỗi phiên trên dài 4–6 phút. Với cá và bọ, chọn loại ghi ảnh tâm liên tục. Sau khi ghi, chạy `.\.venv\Scripts\python.exe -m ai.audit` để xem `datasets/audit.md` và `audit.json`. Công cụ bỏ qua phiên khóa. Đo riêng độ lệch sự kiện với ảnh cùng dòng và ảnh gần nhất.

Trong 138 ảnh học bản 2 có 8 ảnh tre, 4 ảnh xương rồng. Ba bộ đối chiếu chưa có mẫu dương cho hai lớp này. Cần 15–20 ảnh độc lập mỗi lớp. Gỗ, mảnh gỗ, trái rơi, các trạng thái luống, bóng cá, phao, bọ và sinh vật biển chưa có nhãn khung riêng đủ chuẩn. Cần tối thiểu 30 ảnh học và 15 ảnh kiểm tra mỗi lớp. Các đầu phân cảnh và HUD chưa học do thiếu nhãn xác minh. Đầu ra chưa học bị loại khỏi dự đoán.

## Tái hiện thử nghiệm tại máy

Dùng thư mục đích mới. Các lệnh sau đọc dữ liệu cục bộ, không thay trọng số đang sử dụng.

```powershell
$env:TORCH_HOME = "$PWD\.venv\torch"
$py = ".\.venv-cu126\Scripts\python.exe"
& $py -m ai.perception datasets/pre04/learn.json datasets/pre04/repeat --epochs 42 --batch-size 8
& $py -m ai.calibrate_centers datasets/pre04/repeat datasets/pre04/val.json
& $py -m ai.evaluate_regions datasets/round_02/noinput.json datasets/pre04/repeat/results --candidate datasets/pre04/repeat --cuda
& $py -m ai.evaluate_regions datasets/vision_01/check.json datasets/pre04/repeat/trees --candidate datasets/pre04/repeat --replace "Thân cây" --cuda
```

Nhánh `ai.temporal` dùng 16 khung liên tiếp để dự đoán khung kế tiếp. Đầu vào 523 số mỗi khung, gồm đặc trưng, hiệu số hai khung, cờ có mục tiêu, tọa độ và kích thước, công cụ và điểm khớp HUD Nhặt. Xóa đệm khi gián đoạn trên 200 ms hoặc phát hiện rời cảnh chơi. Đã thử xuất và đọc lại ONNX bằng dữ liệu kiểm thử, chưa huấn luyện hành vi thật vòng 04B. Mọi mô hình thử nghiệm giữ `pilot: true`. Định vị khi đóng M vẫn chưa được xác minh.
