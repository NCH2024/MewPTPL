# MewPTPL | Kế hoạch học từ phiên chơi và hiển thị nhận diện

**Trạng thái đề xuất.** Ưu tiên đầu tiên là quan sát chính xác, có thể đối chiếu từng dự đoán với hình và thao tác thật. Mọi thử nghiệm mới trong kế hoạch chỉ đọc hình ảnh và hiển thị kết quả. Không gọi bộ phát phím, không điều khiển chuột, không tự mở M, không quét bản đồ trong lúc quan sát.

## 1. Nên ghi gì trước?

**Đợt đầu chỉ cần bốn phiên ngắn, tổng cộng 13–20 phút.** Mục tiêu là phát hiện thiếu nhãn, sai thời điểm hoặc mất chi tiết trước khi ghi toàn đảo. Theo cấu hình mặc định, nhấn F9 để bắt đầu, F9 lần nữa để kết thúc một phiên và F8 để nghỉ. Dùng cùng cài đặt game, HUD và 10 FPS cho đợt thử. Không mở nội dung riêng tư trong vùng ghi.

| Phiên | Thời lượng gợi ý | Nội dung | Cần nhìn thấy khi phát lại |
|---|---:|---|---|
| A · Hiệu chỉnh | 1–2 phút | Đứng yên, đi, dừng, xoay camera, nhấn ngắn, giữ, nhả, đổi công cụ | Đối chiếu được phím, chuyển động, dụng cụ và thời điểm hình thay đổi |
| B · Cây và vật rơi | 4–6 phút | Tiếp cận từ nhiều phía, chặt theo nhịp thường dùng, nhặt gỗ và trái, đi ngang vài cây | Đủ các nhát, cả nhát hụt nếu có, vật rơi, nhặt xong hoặc bỏ qua |
| C · Hoa và trồng trọt | 4–6 phút | Chuyển công cụ, trồng, tưới, hái, đi qua ô chưa cần chăm | Cùng loại đối tượng ở các trạng thái khác nhau, trước và sau thao tác |
| D · Kiểm tra độc lập | 4–6 phút | Lặp lại B và C theo tuyến khác, có đoạn chỉ đi qua và đứng chờ | Giữ riêng để đo khả năng khái quát. Không dùng để chọn ngưỡng hoặc sửa nhãn huấn luyện |

Để khoảng 2 giây trước khi bắt đầu và sau khi kết thúc mỗi chuỗi nếu thuận tiện. Giữ nguyên nhịp chơi tự nhiên. Nếu có lỗi hoặc hụt, cứ tiếp tục cách bạn thường xử lý. Sao chép [mẫu nhật ký](NHAT_KY_PHIEN_MAU.csv) vào `datasets/` trước khi điền để giữ thông tin riêng trên máy. Ghi tên thư mục phiên, mốc giây tính từ đầu phiên và kết quả. Mỗi dòng có thể là một đoạn. Không cần gán nhãn từng ảnh. Đây là nhật ký cho người đọc, app chưa tự nhập CSV.

**Quyết định sau phiên A.** Phát lại và đối chiếu tối thiểu một lần nhấn giữ, một lần nhấn nhanh, một lần đổi công cụ và một lần rê chuột. Nếu thiếu tín hiệu, dừng thu dài. Kiểm tra phím thực tế có nằm trong danh sách ghi, có dùng con lăn hoặc cần tọa độ bấm tuyệt đối không. Hiện bộ ghi lưu độ dịch chuyển chuột. Không thể suy ra chính xác mọi vị trí bấm từ độ dịch chuyển đó.

### Đợt tiếp theo sau khi kiểm tra chất lượng

| Nhóm | Ví dụ cần thu | Đối chứng và lỗi cần giữ |
|---|---|---|
| Câu cá | Chuẩn bị, chọn vị trí, thao tác thả, chờ, dấu hiệu cần phản ứng, kết quả | Chờ lâu, phản ứng sớm hoặc muộn, tín hiệu giả, mất mục tiêu |
| Bắt bọ | Phát hiện, tiến gần, chọn công cụ, căn hướng, bắt, kiểm tra kết quả | Bọ bị che, vật nhỏ giống bọ, bắt hụt, mục tiêu biến mất |
| Sinh vật biển | Ghi từ trước lúc phát hiện tới khi có kết quả, đánh dấu dấu hiệu nhận biết và thao tác thật | Sóng, bóng, bờ biển, dấu hiệu biến mất, không bắt được |
| Toàn đảo | Chia tuyến theo mốc, đổi góc nhìn, ánh sáng, mật độ cây, đường hẹp, vật cản và bờ biển | Đi qua mục tiêu hợp lệ nhưng chủ động bỏ qua, quay đầu, đổi mục tiêu |
| Định vị riêng | Tại mốc đã biết, đứng yên, ghi cảnh chơi, tự mở M, giữ 2 giây, đóng M và ghi lại cùng cảnh | Hai bên ranh giới, mốc gần giống nhau, mốc bị che, vị trí không chắc chắn. Không khai thác trong vùng cấm |

- Với mỗi kỹ năng mới, bắt đầu bằng **một phiên thử 2–3 phút**. Kiểm tra phím thực dùng có được ghi, vật nhỏ còn nhìn thấy và tín hiệu trước thao tác có đủ khung hình. Nếu thiếu, cập nhật bộ ghi trước khi ghi hàng loạt. Các pha trên là giả thuyết để gán nhãn, cần xác nhận bằng phiên thật.
- Sau khi đạt, hướng tới **ít nhất ba phiên độc lập cho mỗi kỹ năng**, khác tuyến hoặc thời điểm. Mốc thăm dò là 20 chuỗi thành công và 10 tình huống thất bại hoặc bỏ qua mỗi kỹ năng, không xem đó là bằng chứng đã học đủ. Với tình huống hiếm, công bố số mẫu thực tế.
- Chỉ ghi thêm các hoàn cảnh mà báo cáo lỗi cho thấy còn thiếu. Không cần farm toàn đảo lặp lại nếu lỗi nằm ở biểu tượng nhỏ hoặc phím chưa được thu.

## 2. Điểm xuất phát và cách quản lý kho dữ liệu

Đọc báo cáo cục bộ `datasets/audit.md` và `datasets/audit.json`. Chạy lại `python -m ai.audit` sau mỗi đợt. Một khung có đầu vào chưa chứng minh người chơi đang thực hiện kỹ năng nào. Nhiều khung liên tiếp của một nhát chặt vẫn chỉ là một ví dụ.

### Phân bổ hiện tại của 11 phiên

| Nhóm | Số khung | Việc nên làm |
|---|---:|---|
| Có tín hiệu ngoài M trong hai phiên có thao tác | 5.678 | Xem lại từng đoạn. Ưu tiên phiên 14:35 để đối chiếu tương tác và đổi dụng cụ, phiên 14:43 để kiểm tra chuyển cảnh và di chuyển. |
| Không tín hiệu ngoài M trong chính hai phiên này | 997 | Đối chiếu ngữ cảnh để giữ các khoảng nghỉ thật, đặc biệt đoạn chờ. |
| Không tín hiệu ngoài M trong chín phiên còn lại | 18.373 | Chọn ảnh đa dạng để học thị giác và gán nhãn. Không dùng làm ví dụ “không bấm”. |
| Nhận diện là màn hình M | 1.202 | Dùng cho phân cảnh và định vị, loại khỏi mục tiêu học điều khiển. |
| **Tổng** | **26.250** | Có 251 tệp ảnh trùng trong từng phiên, đã nằm trong các nhóm trên. |

Hai phiên có thao tác ghi ở mức đặt 10 FPS. Trong 583 cặp nhấn–nhả ghép được theo tên phím hoặc nút chuột, 75 cặp dưới 100 ms, tính cả đoạn mở M. Cần giữ thời gian sự kiện gốc. Khi huấn luyện, chỉ lấy trạng thái giữ phím từ ảnh chụp có thể làm mất các lượt nhấn nhanh. Với vật nhỏ, ưu tiên thử lưu ảnh cắt chi tiết tại thời điểm có sự kiện trước khi tăng dung lượng cho toàn bộ kho.

Hai phiên này chưa đủ để chia ba tập độc lập theo phiên. Chưa có bằng chứng xác nhận đủ lượt hoàn chỉnh cho câu cá, bắt bọ và sinh vật biển. Chỉ chốt số mẫu sau khi xem lại và đánh dấu kết quả.

- Giữ nguyên ảnh gốc và `actions.jsonl`. Lập chỉ mục theo phiên, đoạn, thời gian và nguồn. Lưu nhãn bổ sung riêng, gồm cảnh, hoạt động, pha, dụng cụ, đối tượng, khung bao, mã theo dõi, kết quả, độ chắc chắn và người xác nhận. Cho phép nhãn **chưa rõ** và **bỏ qua**.
- Tách bốn nhóm gồm thao tác có nhãn, khoảng nghỉ được xác minh, ảnh bổ trợ chưa có nhãn và ảnh loại khỏi học điều khiển. Dùng cả `keys`, `events`, `mouse` và trạng thái cửa sổ. Không suy ra đứng yên khi bộ ghi mất nhãn. Loại bản đồ, menu, tải cảnh, mất focus và đoạn đứt thời gian khỏi cả đầu vào lẫn đích dự đoán thao tác.
- Chia theo phiên và tuyến trước khi tạo chuỗi. Gom đoạn gần trùng vào cùng tập. Giữ riêng train, validation và test cho từng kỹ năng. Khi thiếu phiên, chỉ báo cáo thăm dò. Khóa tập test, không dùng ảnh của nó để học đặc trưng, chọn mẫu, tinh chỉnh hay đặt ngưỡng.
- Với kho lớn, lưu phiên bản danh sách tệp, nhãn, tập chia và cấu hình. Đọc theo lô, chỉ tính lại cho phiên thay đổi. Chọn mẫu theo **số chuỗi riêng biệt**, giảm các cảnh đứng yên lặp, giữ các trường hợp dễ nhầm. Không xoá bản gốc.
- Mỗi vòng lưu phiên bản dữ liệu, mô hình, ngưỡng, kết quả theo kỹ năng và danh sách sai có thể phát lại. Luôn giữ phiên bản tốt nhất trước đó để quay lại.

## 3. Mười sáu bước học và kiểm chứng

Mỗi bước giải quyết một sai số cụ thể. Một bước có thể cần nhiều vòng huấn luyện. Chỉ chuyển bước khi có bằng chứng từ phiên độc lập hoặc đánh dấu rõ giới hạn thử nghiệm.

| Bước | Việc làm | Điều kiện đánh giá |
|---|---|---|
| 01 · Đồng bộ | Đo thời gian lấy hình, lấy phím, sự kiện nhấn nhả và độ trễ hình. Đối chiếu thao tác ngắn, nhấn giữ và Tab với phát lại. | Có phân bố sai lệch, ghi nhận phím thiếu và khoảng mất hình. Tạm dừng thu dài nếu một thao tác thiết yếu bị mất. |
| 02 · Phân cảnh | Phân biệt chơi, M, menu, túi đồ, hội thoại, tải, chuyển cảnh và không rõ. | Đo nhầm lẫn từng loại. Cắt lịch sử khi đổi cảnh. Không có chuỗi học thao tác bắc qua đoạn bị loại trong bộ kiểm tra. |
| 03 · Mốc so sánh | Chạy lại mô hình hiện có trên phiên có nhãn với lịch sử thao tác thật và với lịch sử dự đoán riêng. | Báo cáo F1 từng phím, lỗi hướng chuột và lỗi tích lũy theo thời gian. So với dự đoán giữ nguyên hành động trước. |
| 04 · Học hình ảnh | So sánh MobileNetV3-Small có sẵn với phiên bản học thêm từ ảnh bổ trợ thuộc tập train. | Cùng tập chia, cùng ngân sách. Chỉ giữ ảnh bổ trợ khi giúp nhận diện hoặc học hành vi trên validation. |
| 05 · Phát hiện vật thể | Gán khung bao cho cây, gỗ, trái, hoa, luống, bọ, dấu hiệu cá và sinh vật biển đã xác minh. Phân biệt vật thể với biểu tượng HUD. | Đo precision, recall và AP theo lớp, kích thước, vùng sáng và che khuất. Có ảnh âm không chứa mục tiêu. |
| 06 · Theo dõi | Nối các phát hiện qua khung, gán mã tạm, xử lý khuất và mất dấu khi xoay camera. | Đếm đổi nhầm mã, mất dấu, khung bao rung và nhận trùng một vật. Hủy mã khi đổi cảnh. |
| 07 · Hiểu trạng thái | Nhận diện dụng cụ, lời nhắc tương tác và tình trạng đối tượng trước/sau thao tác. | Phân biệt có vật, có thể tương tác, đã xong và chưa đủ bằng chứng. Đo nhầm trạng thái theo lớp. |
| 08 · Định vị và vùng | So khớp mốc cảnh chơi với các cặp ảnh M có vị trí xác nhận. Tách vị trí trên màn hình khỏi tọa độ đảo. | Báo cáo tỷ lệ có vị trí, sai số trung vị và P95, nhầm phía ranh giới. Không dùng tọa độ cũ khi mất mốc. |
| 09 · Chọn mục tiêu | Kết hợp hoạt động, hướng nhìn, công cụ, mục tiêu đang theo dõi, vùng và khả năng bỏ qua. | Đo tỷ lệ chọn đúng mục tiêu và tỷ lệ từ chối hợp lý khi nhiều vật giống nhau hoặc có xung đột. |
| 10 · Học nhịp thao tác | Học bấm, giữ, nhả, xoay camera và thời gian chờ từ sự kiện thật. Tách dự đoán phím khỏi nhận diện hoạt động. | Đo lỗi thời điểm theo mili giây, thời lượng giữ, số thao tác thừa và thiếu. Không lấy phím tương lai làm đầu vào. |
| 11 · Chặt và nhặt | Học chuỗi tiếp cận, chọn rìu, xác nhận từng nhát, nhận vật rơi, chuyển sang nhặt và kết thúc. | Đếm nhát có hiệu lực, nhát hụt và vật còn sót. Ba nhát là nhịp tham khảo, chỉ tăng bộ đếm khi có bằng chứng. |
| 12 · Hoa và trồng trọt | Tách trồng, tưới, hái, đổi dụng cụ và đi qua. Lưu trạng thái theo từng ô hoặc vật trong một lượt. | Đo nhầm dụng cụ, tưới lặp, bỏ sót và tương tác nhầm ô. |
| 13 · Câu cá | Học phân biệt chờ và thời điểm có dấu hiệu cần phản ứng, sau đó phân loại kết quả. | Đo báo giả trong thời gian chờ, bỏ lỡ sự kiện, phản ứng sớm/muộn. Đối chiếu theo từng lượt câu. |
| 14 · Bọ và sinh vật biển | Huấn luyện, đánh giá riêng hai nhóm. Dùng vùng ảnh chi tiết, dấu hiệu chuyển động và bối cảnh. | Tách kết quả từng nhóm, kiểm tra nhầm nền, mất dấu và hụt. Không gộp điểm để che nhóm yếu. |
| 15 · Suy luận theo diễn biến | Dùng trạng thái nhiệm vụ và ký ức ngắn để so sánh mục tiêu, ước lượng kết quả mong đợi và xác nhận bằng hình tiếp theo. | Phát lại cả tuyến. Đo hoàn tất chuỗi dự đoán, chuyển pha sai, lặp vô hạn và khả năng dừng khi chưa rõ. |
| 16 · Học từ lỗi | Gom clip bất đồng, độ tin cậy thấp và lỗi có độ tin cậy cao. Người dùng xác nhận kết quả, trộn mẫu cũ và mới rồi huấn luyện lại. | So sánh với bản trước theo từng kỹ năng, kiểm tra quên kỹ năng cũ, đối chiếu PyTorch/ONNX và chạy quan sát trên phiên mới. |

### Cách kết luận một vòng học

- Ưu tiên dự đoán đúng **cả chuỗi** trên phát lại, gồm đúng đối tượng, đúng pha và đúng thời điểm. Đây là độ khớp với lượt chơi đã ghi. Không suy ra tỷ lệ thành công khi tự điều khiển game.
- Ghi cả tử số và mẫu số, thống kê theo phiên. Đặt ngưỡng từ validation theo từng lớp. Phân biệt điểm tin cậy thô và xác suất đã hiệu chỉnh. Luôn báo cáo số trường hợp hệ thống từ chối dự đoán.
- Khi sai nhận diện, quay về bước 04–07. Khi đúng vật nhưng sai thao tác, kiểm tra bước 09–14. Khi sai sau nhiều hành động liên tiếp, kiểm tra bước 15 và độ lệch giữa lịch sử thật với lịch sử tự dự đoán. Chỉ dùng test khóa cho lần đánh giá phát hành.
- Sai vùng, ảnh quá cũ, mất focus hoặc dữ liệu không nhất quán phải dẫn đến **chưa xác định** hoặc **bị chặn**. Một trường hợp hiển thị nhầm quyền ở vùng cấm là lý do dừng phát hành để điều tra.

## 4. Cập nhật trích xuất ngữ cảnh

Hiện tại `ai/dataset.py` dùng 8 ảnh 224 × 224 và lịch sử thao tác. `ai/model.py` dùng GRU để dự đoán phím và chuyển động chuột. `ai/inference.py` có tùy chọn phân loại biểu tượng ở vùng cố định. Cần thêm bộ phát hiện trả về vị trí từng vật để vẽ khung trên toàn cảnh.

| Tầng | Dữ liệu và xử lý dự kiến |
|---|---|
| Đầu vào | Mã phiên, mã khung, thời gian chụp, kích thước vùng game, DPI, FPS thực, độ trễ và trạng thái focus. Đo riêng thời điểm lấy thao tác và ảnh. |
| Hình ảnh | Giữ tỷ lệ khi co ảnh, lưu phần đệm và phép đổi tọa độ. Dùng toàn cảnh cho ngữ cảnh, vùng chi tiết cho vật nhỏ, vùng HUD cho công cụ và lời nhắc. So sánh với ảnh gốc trước khi quyết định tăng độ phân giải ghi. |
| Thời gian | Giữ mốc so sánh 8 khung, thử thêm cửa sổ 2–4 giây và bộ nhớ theo sự kiện cho các pha chờ dài. Dùng thời gian thật, xóa lịch sử khi gián đoạn. |
| Tình huống | Cảnh, hoạt động, pha, công cụ, mục tiêu, bằng chứng vừa quan sát, số lần tương tác đã xác nhận, vị trí và tuổi thông tin. Phân biệt “không thấy” với “không tồn tại”. |
| Quyết định | Trả các ứng viên hành động, điểm, lý do chọn hoặc chờ, điều kiện chặn, kết quả mong đợi. Chỉ dùng dữ liệu đã có tại thời điểm dự đoán. Khung sau chỉ dùng để xác nhận hoặc gán nhãn. |

Hộp nổi có thể hiển thị **Cây #12 · Rìu · 2/3 nhát đã xác nhận**. Dòng dưới hiển thị **Chờ xác nhận nhát tiếp theo**. Nếu chuyển mục tiêu, mất dấu hoặc xuất hiện vật rơi, cập nhật pha theo bằng chứng. Khi không xác nhận được vị trí, hiển thị **Vùng chưa rõ · Chỉ quan sát**. Mỗi giải thích phải truy được về tín hiệu đã ghi.

### Phân công theo module khi triển khai

| Nơi thay đổi | Trách nhiệm |
|---|---|
| `recorder/`, `ai/audit.py`, `ai/dataset.py` | Thời gian, chỉ mục, tệp nhãn bổ sung, cắt cảnh, chia tập và phát lại. Kiểm tra độ lệch vì bộ ghi hiện lấy thao tác trước khi chụp ảnh. |
| `ai/` | Tách đầu ra của bộ phát hiện vật thể, theo dõi, ước lượng trạng thái và dự đoán hành vi. Giữ đường nạp mô hình ONNX cũ. Mô hình thiếu bộ phát hiện phải báo chưa hỗ trợ vẽ khung. |
| `safety/` | Đánh giá vùng, độ mới của vị trí và lý do từ chối. Giữ cơ chế khóa khi chưa có bằng chứng. |
| `controller/` | Tạo luồng quan sát riêng, tách khỏi lệnh thực thi. Phát cùng một bản kết quả theo mã khung tới giao diện và lớp nổi. Khi xem trực tiếp, đánh dấu rõ nguồn lịch sử là thao tác thật, dự đoán trước đó hay không có dữ liệu. |
| `ui/` và `overlay/` dự kiến | Flet hiển thị chi tiết và cấu hình. Cửa sổ nổi Windows chỉ nhận bản kết quả để vẽ. Kiểm tra không chiếm focus và không nhận sự kiện chuột của game. |
| `tests/` | Phát lại đoạn đã gán nhãn, kiểm tra căn tọa độ, độ trễ và ảnh sạch. Dùng thiết bị đầu vào giả khiến bài kiểm thử thất bại nếu luồng quan sát cố gửi lệnh. |

## 5. Hai lớp nổi độc lập trên Windows

**Tách hẳn luồng quan sát khỏi bộ điều khiển.** Luồng mới chỉ nhận ảnh và trạng thái, không tạo `WindowsInput` hay `InputExecutor`, không kích hoạt bộ quét. Không đọc bộ nhớ, gắn mã hay can thiệp tiến trình game.

1. **Khung nhận diện** bám vùng nội dung game, viền mảnh, tên, mã đối tượng và điểm tin cậy. Làm nổi mục tiêu đang theo dõi. Cho chọn lớp cần xem, ngưỡng và số nhãn tối đa. Không vẽ vùng bảo tồn lên cảnh 3D nếu chưa có phép chiếu được kiểm chứng.
2. **Hộp trạng thái né chuột** khoảng 250 × 90 điểm ảnh logic, tối đa ba dòng gồm cảnh và mục tiêu, pha và dự đoán, trạng thái an toàn. Chọn góc ít che HUD, mục tiêu và con trỏ. Đề xuất né khi chuột cách dưới 80 px, chỉ quay lại sau khi ra xa 140 px trong 0,5 giây. Nếu mọi góc đều vướng, thu thành một dòng hoặc ẩn. Hộp không nhận click và không di chuyển con trỏ.
3. **Đồng bộ hiển thị** dùng cùng mã khung cho ảnh, khung bao, hộp nổi và bảng chi tiết. Theo dõi thay đổi cửa sổ, tỷ lệ DPI và màn hình. Ẩn khi mất focus, thu nhỏ game, kết quả quá cũ hoặc F10. Nếu kiểu hiển thị game không hỗ trợ lớp nổi ngoài, chuyển sang xem trong app.
4. **Chống tự nhận diện lớp nổi** dùng ảnh sạch trước khi vẽ. Kiểm tra riêng đường chụp đang dùng bằng mẫu thử dễ phát hiện. Nếu ảnh chụp chứa nét vẽ hoặc không xác nhận được ảnh sạch, tắt lớp nổi trên game và chỉ vẽ trên bản xem trước trong app. Không lưu khung đã vẽ làm ảnh huấn luyện.
5. **Hiệu năng** tách chụp, suy luận và vẽ khỏi luồng Flet. Chỉ giữ khung mới nhất, đếm khung bỏ. Mục tiêu thử ban đầu là 10 lần nhận diện/giây, độ trễ P95 từ chụp đến vẽ dưới 200 ms. Ẩn khung cũ quá 300 ms. Đo riêng tín hiệu ngắn trước khi dùng các mốc này cho câu cá hoặc bắt bọ.

## 6. Bảng chi tiết trong Flet

Giữ bốn tab hiện có. Đặt nút **Quan sát** và bảng **Nhận diện trực tiếp** ở Home. Khi cửa sổ rộng, ảnh và danh sách mục tiêu nằm cạnh nhau. Khi hẹp, dùng các nhóm có thể thu gọn. Đưa so sánh phiên bản và lỗi từng lớp vào Model.

| Nhóm | Thông tin cần hiển thị |
|---|---|
| Đầu vào | Nguồn ảnh, kích thước gốc và sau xử lý, mã khung, FPS yêu cầu/thực, thời gian, lịch sử hợp lệ, vùng cắt, phím và chuột chỉ khi đang ghi có chủ đích |
| Đối tượng | Lớp, mã theo dõi, khung x/y/rộng/cao, điểm, ngưỡng, tuổi, mất dấu, trạng thái và ảnh cắt để đối chiếu |
| Ngữ cảnh | Cảnh, hoạt động, pha, công cụ, mục tiêu gần nhất, số lần đã xác nhận, vị trí, độ tin cậy và thời điểm quan sát cuối |
| Đầu ra | Ba ứng viên cao nhất nếu có, điểm nhấn/giữ, dx/dy, thời điểm dự kiến, bằng chứng, bộ lọc và lý do. Tách thao tác người chơi, dự đoán và trạng thái **0 lệnh gửi** |
| Hiệu năng | Phiên bản mô hình, CPU/GPU thực dùng, thời gian chụp, xử lý, suy luận, vẽ, P50/P95 tổng, khung bị bỏ và trạng thái ảnh sạch |
| Sửa lỗi | Chọn một dự đoán, xem lại đoạn trước/sau đã cho phép lưu, sửa mục tiêu, pha hay kết quả. Giữ nhãn sửa riêng và duyệt trước khi đưa vào train |

## 7. Thứ tự giao tính năng

- [ ] **Đợt 1 — Bộ ghi và phát lại.** Đo độ trễ, đọc nhãn phụ, tách cảnh, kiểm tra các phiên A–D và khóa tập đánh giá. Nếu thiếu phím hoặc vật nhỏ mất sau khi thu ảnh, ưu tiên sửa ở đây.
- [x] **Đợt 2 — Quan sát trong app.** Phát lại một clip cây hoặc hoa, hiển thị khung thật từ bộ phát hiện, ngữ cảnh, dự đoán và lý do. Không tạo thiết bị đầu vào. Có thể phát lại khi chưa mở game.
- [x] **Đợt 3 — Lớp nổi.** Kiểm tra né chuột, click xuyên, không đổi focus, F10, thay đổi kích thước, DPI, nhiều màn hình, ảnh sạch và độ trễ. Thử khi ghi và khi chỉ xem.
- [ ] **Đợt 4 — Học theo kỹ năng.** Cây và hoa trước, sau đó trồng trọt, câu cá, bọ, sinh vật biển. Mỗi nhóm có báo cáo lỗi và đề nghị ghi bù riêng.
- [ ] **Đợt 5 — Toàn đảo.** Đối chiếu mốc, vùng cấm, chuyển nhiệm vụ, suy giảm qua chuỗi dài và phiên chưa từng dùng để học. Giữ chế độ chỉ quan sát.

**Tiêu chí nghiệm thu chung** gồm không có lệnh do luồng quan sát phát ra, không có nét vẽ trong ảnh đầu vào đã kiểm tra, mất focus thì ẩn, F10 dừng, dự đoán truy được về đúng khung và không tự thay đổi vùng cấm. Không dùng điểm trung bình cao để bỏ qua lỗi vùng cấm hoặc sai lệch dữ liệu.

Xem tổng hợp toàn bộ vấn đề phát sinh từ Vòng 01 đến Vòng 03 và các thông số kỹ thuật cần khắc phục trước khi vào Vòng 04+ tại [VAN_DE_NHAN_DIEN_V1_V3.txt](VAN_DE_NHAN_DIEN_V1_V3.txt).
